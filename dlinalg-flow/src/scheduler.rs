//! The state shared by the coordinator and the workers.

use crate::coordinator::Request;
use crate::gang::{Barrier, Cancelled, Launched, Member, Route};
use crate::graph::{Accesses, Graph, Id, Kind};
use crate::{Context, Stats};
#[cfg(test)]
use loom::sync::{Condvar, Mutex, MutexGuard};
use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
#[cfg(not(test))]
use std::sync::{Condvar, Mutex, MutexGuard};

#[cfg(test)]
mod tests;

pub(crate) type Panic = Box<dyn Any + Send>;
pub(crate) type Compute<'env> = Box<dyn FnOnce(&Context<'_>) + Send + 'env>;

/// What the graph holds for a node. Everything but a normal task is run or
/// launched by the coordinator, which keeps the closures on its own side.
pub(crate) enum Job<'env> {
    Normal {
        accesses: Accesses,
        task: Compute<'env>,
    },
    Coordinator,
}

#[derive(Default)]
pub(crate) struct State<'env> {
    pub(crate) graph: Graph<Job<'env>>,
    pub(crate) panic: Option<Panic>,
    closed: bool,
    next_datum: Id,
    pub(crate) stats: Stats,
    /// Bumped on every change the coordinator may be sleeping on.
    pub(crate) version: u64,
    pub(crate) gang: Option<Launched<'env>>,
    /// Workers running a normal task, plus the reserved lanes of the gang
    /// whose members have not returned.
    busy: usize,
    pub(crate) requests: VecDeque<Request<'env>>,
}

pub(crate) struct Scheduler<'env> {
    state: Mutex<State<'env>>,
    changed: Condvar,
    /// The only lasting owners of the communicators, so that they are dropped
    /// on the coordinator; chain handles hold weak references.
    chains: Mutex<Vec<Box<dyn Send + 'env>>>,
    pub(crate) multi_rank: bool,
    on_fatal: fn(&str) -> !,
}

// Internal unwind used to leave user submission on cancellation. The original
// payload remains in the scheduler until all participants have left.
pub(crate) struct Unwind;

enum Work<'env> {
    Task(Id, Accesses, Compute<'env>),
    Gang {
        index: usize,
        width: usize,
        body: crate::gang::Body<'env>,
        accesses: Arc<Accesses>,
        barrier: Arc<Barrier>,
    },
}

fn abort(message: &str) -> ! {
    eprintln!("dlinalg-flow: fatal: {message}");
    std::process::abort()
}

fn message(panic: &Panic) -> String {
    if let Some(text) = panic.downcast_ref::<&str>() {
        (*text).to_owned()
    } else if let Some(text) = panic.downcast_ref::<String>() {
        text.clone()
    } else if let Some(error) = panic.downcast_ref::<crate::Fatal>() {
        error.to_string()
    } else {
        "panic".to_owned()
    }
}

impl<'env> Scheduler<'env> {
    pub(crate) fn new(options: &crate::Options) -> Self {
        Self {
            state: Mutex::default(),
            changed: Condvar::new(),
            chains: Mutex::default(),
            multi_rank: options.multi_rank,
            on_fatal: options.on_fatal.unwrap_or(abort),
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, State<'env>> {
        self.state.lock().unwrap()
    }

    /// Announce a change to everybody who may be sleeping.
    pub(crate) fn wake(&self, state: &mut State<'env>) {
        state.version += 1;
        self.changed.notify_all();
    }

    /// Sleep until something changes after `seen`.
    pub(crate) fn sleep(&self, seen: u64) {
        let mut state = self.lock();
        while state.version == seen && state.panic.is_none() {
            state = self.changed.wait(state).unwrap();
        }
    }

    pub(crate) fn datum_id(&self) -> Id {
        let mut state = self.lock();
        let id = state.next_datum;
        state.next_datum += 1;
        id
    }

    pub(crate) fn keep(&self, chain: Box<dyn Send + 'env>) {
        self.chains.lock().unwrap().push(chain);
    }

    pub(crate) fn set_width(&self, width: usize) {
        self.lock().stats.participants = width;
    }

    pub(crate) fn insert(
        &self,
        parent: Option<Id>,
        accesses: Accesses,
        early: Vec<Id>,
        kind: Kind,
        job: Job<'env>,
    ) -> Id {
        let mut state = self.lock();
        if state.panic.is_some() {
            drop(state);
            self.unwind();
        }
        let id = state.graph.insert(parent, accesses, early, kind, job);
        state.stats.peak_outer = state.stats.peak_outer.max(state.graph.outer_len());
        self.wake(&mut state);
        id
    }

    /// Queue a gang member's operation for the coordinator.
    pub(crate) fn request(&self, request: Request<'env>) -> Result<(), Cancelled> {
        let mut state = self.lock();
        if state.panic.is_some() {
            return Err(Cancelled);
        }
        state.requests.push_back(request);
        self.wake(&mut state);
        Ok(())
    }

    fn next(&self) -> Option<Work<'env>> {
        let mut state = self.lock();
        // Try briefly before parking; the mutex is never held while spinning.
        let mut spins = if cfg!(test) { 1 } else { 8 };
        loop {
            if state.panic.is_some() || state.closed {
                return None;
            }
            if let Some(work) = Self::join_gang(&mut state) {
                return Some(work);
            }
            if let Some((id, Job::Normal { accesses, task })) =
                state.graph.claim(&[Kind::High, Kind::Normal])
            {
                state.busy += 1;
                return Some(Work::Task(id, accesses, task));
            }
            if spins > 0 {
                spins -= 1;
                drop(state);
                std::hint::spin_loop();
                state = self.lock();
            } else {
                state = self.changed.wait(state).unwrap();
            }
        }
    }

    /// Take a lane of the launched gang for a free worker.
    ///
    /// Rule G4: the first worker to take a lane reserves all of them at once,
    /// and only when that many workers are free. Until then free workers keep
    /// running normal tasks; afterwards each takes a lane before any task.
    fn join_gang(state: &mut State<'env>) -> Option<Work<'env>> {
        let workers = state.stats.participants.saturating_sub(1);
        let gang = state.gang.as_mut()?;
        if gang.joined == gang.width {
            return None;
        }
        if gang.joined == 0 {
            if state.busy + gang.width > workers {
                return None;
            }
            state.busy += gang.width;
        }
        let index = gang.joined;
        gang.joined += 1;
        Some(Work::Gang {
            index,
            width: gang.width,
            body: gang.body.clone(),
            accesses: gang.accesses.clone(),
            barrier: gang.barrier.clone(),
        })
    }

    /// Run a normal task; `worker` is false on the coordinator.
    pub(crate) fn compute(
        &self,
        id: Id,
        owner: &Arc<()>,
        accesses: Accesses,
        task: Compute<'env>,
        worker: bool,
    ) {
        match catch_unwind(AssertUnwindSafe(|| {
            task(&Context {
                owner,
                accesses: &accesses,
            })
        })) {
            Ok(()) => {
                let mut state = self.lock();
                state.graph.complete_job(id);
                state.stats.tasks += 1;
                state.busy -= usize::from(worker);
                self.wake(&mut state);
            }
            Err(panic) => self.cancel(panic),
        }
    }

    pub(crate) fn work(&self, owner: &Arc<()>) {
        while let Some(work) = self.next() {
            match work {
                Work::Task(id, accesses, task) => {
                    self.compute(id, owner, accesses, task, true);
                }
                Work::Gang {
                    index,
                    width,
                    body,
                    accesses,
                    barrier,
                } => {
                    if barrier.wait().is_err() {
                        continue;
                    }
                    let member = Member {
                        index,
                        width,
                        context: Context {
                            owner,
                            accesses: &accesses,
                        },
                        barrier: &barrier,
                        route: Route::Queue(self),
                    };
                    match catch_unwind(AssertUnwindSafe(|| body(&member))) {
                        Ok(()) => self.leave_gang(),
                        Err(panic) => self.cancel(panic),
                    }
                }
            }
        }
    }

    pub(crate) fn leave_gang(&self) {
        let mut state = self.lock();
        let gang = state.gang.as_mut().expect("a member's gang is launched");
        gang.left += 1;
        let done = (gang.left == gang.width).then_some(gang.id);
        state.busy -= 1;
        if let Some(id) = done {
            state.gang = None;
            state.graph.complete_job(id);
            state.stats.gangs += 1;
            self.wake(&mut state);
        }
    }

    pub(crate) fn cancel(&self, panic: Panic) {
        let mut state = self.lock();
        if state.panic.is_none() {
            state.panic = Some(panic);
        }
        if let Some(gang) = &state.gang {
            gang.barrier.cancel();
        }
        // Dropping the queued requests wakes the members waiting for them.
        let requests = std::mem::take(&mut state.requests);
        self.wake(&mut state);
        drop(state);
        drop(requests);
    }

    /// With several ranks the others may wait forever for this one, so the run
    /// cannot be abandoned: call `on_fatal`. Coordinator only.
    pub(crate) fn escalate(&self) {
        if !self.multi_rank {
            return;
        }
        let text = self.lock().panic.as_ref().map(message);
        if let Some(text) = text {
            (self.on_fatal)(&text);
        }
    }

    /// Leave the coordinator's current position after a cancellation.
    pub(crate) fn unwind(&self) -> ! {
        self.escalate();
        resume_unwind(Box::new(Unwind))
    }

    /// Cancel the run from the coordinator, before anything in flight is dropped.
    pub(crate) fn die(&self, panic: Panic) -> ! {
        self.cancel(panic);
        self.unwind()
    }

    pub(crate) fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        self.wake(&mut state);
    }

    pub(crate) fn finish(self, team_refused: bool) -> Stats {
        let Self { state, chains, .. } = self;
        let mut state = state.into_inner().unwrap();
        let panic = state.panic.take();
        let stats = Stats {
            team_refused,
            ..state.stats
        };
        drop(state);
        if let Some(panic) = panic {
            // The chains are dropped by the unwinding, so that communicators
            // can tell a cancelled run from a completed one.
            resume_unwind(panic);
        }
        drop(chains);
        stats
    }
}
