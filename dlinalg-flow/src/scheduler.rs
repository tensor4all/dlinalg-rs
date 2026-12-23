use crate::graph::{Accesses, Graph, Id};
use crate::{Context, Flow, Stats};
#[cfg(test)]
use loom::sync::{Condvar, Mutex};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(not(test))]
use std::sync::{Condvar, Mutex};

#[cfg(test)]
mod tests;

type Panic = Box<dyn Any + Send>;
type Compute<'env> = Box<dyn FnOnce(&Context<'_>) + Send + 'env>;
type Expand<'env> = Box<dyn FnOnce(&mut Flow<'_, 'env>, &Context<'_>) + Send + 'env>;

pub(crate) enum Job<'env> {
    Normal {
        accesses: Accesses,
        task: Compute<'env>,
    },
    Expansion {
        inputs: Accesses,
        scope: Accesses,
        expand: Expand<'env>,
    },
}

#[derive(Default)]
struct State<'env> {
    graph: Graph<Job<'env>>,
    panic: Option<Panic>,
    closed: bool,
    next_datum: Id,
    stats: Stats,
}

#[derive(Default)]
pub(crate) struct Scheduler<'env> {
    state: Mutex<State<'env>>,
    changed: Condvar,
}

// Internal unwind used to leave user submission on cancellation. The original
// payload remains in the scheduler until all participants have left.
struct Cancelled;

impl<'env> Scheduler<'env> {
    pub(crate) fn datum_id(&self) -> Id {
        let mut state = self.state.lock().unwrap();
        let id = state.next_datum;
        state.next_datum += 1;
        id
    }

    pub(crate) fn set_width(&self, width: usize) {
        self.state.lock().unwrap().stats.participants = width;
    }

    pub(crate) fn insert(
        &self,
        parent: Option<Id>,
        accesses: Accesses,
        lane: usize,
        job: Job<'env>,
    ) {
        let mut state = self.state.lock().unwrap();
        if state.panic.is_some() {
            drop(state);
            resume_unwind(Box::new(Cancelled));
        }
        state.graph.insert(parent, accesses, lane, job);
        state.stats.peak_outer = state.stats.peak_outer.max(state.graph.outer);
        self.changed.notify_all();
    }

    fn next(
        &self,
        coordinator: bool,
        done: impl Fn(&Graph<Job<'env>>) -> bool,
    ) -> Option<(Id, Job<'env>)> {
        let mut state = self.state.lock().unwrap();
        // Try briefly before parking; the mutex is never held while spinning.
        let mut spins = if cfg!(test) { 1 } else { 8 };
        loop {
            if state.panic.is_some() {
                drop(state);
                if coordinator {
                    resume_unwind(Box::new(Cancelled));
                }
                return None;
            }
            if state.closed || done(&state.graph) {
                return None;
            }
            if let Some(job) = state.graph.claim(coordinator) {
                return Some(job);
            }
            if spins > 0 {
                spins -= 1;
                drop(state);
                std::hint::spin_loop();
                state = self.state.lock().unwrap();
            } else {
                state = self.changed.wait(state).unwrap();
            }
        }
    }

    fn compute(&self, id: Id, owner: &std::sync::Arc<()>, accesses: Accesses, task: Compute<'env>) {
        match catch_unwind(AssertUnwindSafe(|| {
            task(&Context {
                owner,
                accesses: &accesses,
            })
        })) {
            Ok(()) => self.complete(id, false),
            Err(panic) => self.cancel(panic),
        }
    }

    pub(crate) fn work(&self, owner: &std::sync::Arc<()>) {
        while let Some((id, Job::Normal { accesses, task })) = self.next(false, |_| false) {
            self.compute(id, owner, accesses, task);
        }
    }

    pub(crate) fn pump(&self, flow: &mut Flow<'_, 'env>, done: impl Fn(&Graph<Job<'env>>) -> bool) {
        while let Some((id, job)) = self.next(true, &done) {
            match job {
                Job::Normal { accesses, task } => self.compute(id, flow.owner, accesses, task),
                Job::Expansion {
                    inputs,
                    scope,
                    expand,
                } => {
                    let ctx = Context {
                        owner: flow.owner,
                        accesses: &inputs,
                    };
                    let mut children = Flow {
                        expansion: Some((id, &scope)),
                        ..*flow
                    };
                    match catch_unwind(AssertUnwindSafe(|| expand(&mut children, &ctx))) {
                        Ok(()) => self.complete(id, true),
                        Err(panic) => {
                            self.cancel(panic);
                            resume_unwind(Box::new(Cancelled));
                        }
                    }
                }
            }
        }
    }

    fn complete(&self, id: Id, expansion: bool) {
        let mut state = self.state.lock().unwrap();
        state.graph.complete_job(id);
        if expansion {
            state.stats.expansions += 1;
        } else {
            state.stats.tasks += 1;
        }
        self.changed.notify_all();
    }

    pub(crate) fn cancel(&self, panic: Panic) {
        let mut state = self.state.lock().unwrap();
        if state.panic.is_none() {
            state.panic = Some(panic);
        }
        self.changed.notify_all();
    }

    pub(crate) fn close(&self) {
        self.state.lock().unwrap().closed = true;
        self.changed.notify_all();
    }

    pub(crate) fn finish(self, team_refused: bool) -> Stats {
        let mut state = self.state.into_inner().unwrap();
        if let Some(panic) = state.panic.take() {
            resume_unwind(panic);
        }
        Stats {
            team_refused,
            ..state.stats
        }
    }
}
