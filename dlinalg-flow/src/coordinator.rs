//! What only the coordinator does: expansions, starting and polling operations,
//! and launching gangs. It never blocks in an operation (rule G1).

use crate::gang::{Barrier, Body, Launched, Member, Route};
use crate::graph::{Accesses, Id, Kind};
use crate::scheduler::{Job, Scheduler};
use crate::{Context, Fatal, Flow, Options};
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

/// A started operation together with what happens when it completes.
pub(crate) trait InFlight<'env> {
    fn poll(&mut self) -> Result<bool, Fatal>;
    fn finish(self: Box<Self>, owner: &Arc<()>);
}

pub(crate) type Started<'env> = Result<Box<dyn InFlight<'env> + 'env>, Fatal>;
/// A gang member's operation, waiting for the coordinator to start it.
pub(crate) type Request<'env> = Box<dyn FnOnce() -> Started<'env> + Send + 'env>;
pub(crate) type Start<'env> = Box<dyn FnOnce(&Arc<()>) -> Started<'env> + 'env>;
pub(crate) type Expand<'env> = Box<dyn FnOnce(&mut Flow<'_, 'env>, &Context<'_>) + 'env>;
pub(crate) type Width<'env> = Box<dyn FnOnce(&Context<'_>) -> usize + 'env>;

pub(crate) struct Gang<'env> {
    pub(crate) accesses: Arc<Accesses>,
    /// Taken when the width is computed, at the start of the gang.
    pub(crate) width: Option<Width<'env>>,
    pub(crate) computed: usize,
    pub(crate) body: Body<'env>,
}

pub(crate) enum Held<'env> {
    Comm(Start<'env>),
    Expansion {
        inputs: Accesses,
        scope: Accesses,
        expand: Expand<'env>,
    },
    Gang(Gang<'env>),
}

struct Active<'env> {
    /// The communication task, or `None` for a gang member's request.
    node: Option<Id>,
    operation: Box<dyn InFlight<'env> + 'env>,
}

/// Coordinator-only state; nothing here needs to be `Send`.
#[derive(Default)]
pub(crate) struct Local<'env> {
    pub(crate) jobs: HashMap<Id, Held<'env>>,
    active: Vec<Active<'env>>,
}

/// Start whatever is ready and test everything in flight, without blocking.
pub(crate) fn progress<'env>(
    scheduler: &Scheduler<'env>,
    local: &RefCell<Local<'env>>,
    owner: &Arc<()>,
) {
    // Requests of the running gang first: its members are waiting.
    loop {
        let request = scheduler.lock().requests.pop_front();
        let Some(request) = request else { break };
        match request() {
            Ok(operation) => local.borrow_mut().active.push(Active {
                node: None,
                operation,
            }),
            Err(error) => scheduler.die(Box::new(error)),
        }
    }
    loop {
        let claimed = scheduler.lock().graph.claim(&[Kind::Comm]);
        let Some((id, _)) = claimed else { break };
        let Some(Held::Comm(start)) = local.borrow_mut().jobs.remove(&id) else {
            unreachable!("a communication node holds its start closure");
        };
        match start(owner) {
            Ok(operation) => local.borrow_mut().active.push(Active {
                node: Some(id),
                operation,
            }),
            Err(error) => scheduler.die(Box::new(error)),
        }
        // The chain is free for the next operation from here on.
        let mut state = scheduler.lock();
        state.graph.started(id);
        scheduler.wake(&mut state);
    }
    let mut index = 0;
    loop {
        // The operation stays in the list while it is polled, so that a panic
        // does not drop it before `on_fatal` has run.
        let polled = match local.borrow_mut().active.get_mut(index) {
            Some(active) => active.operation.poll(),
            None => break,
        };
        match polled {
            Ok(false) => index += 1,
            Ok(true) => {
                let done = local.borrow_mut().active.swap_remove(index);
                done.operation.finish(owner);
                if let Some(id) = done.node {
                    let mut state = scheduler.lock();
                    state.graph.complete_job(id);
                    state.stats.comms += 1;
                    scheduler.wake(&mut state);
                }
            }
            Err(error) => scheduler.die(Box::new(error)),
        }
    }
}

/// The front gang, its width computed, if rules G2 and G3 let it start now.
fn startable_gang<'env>(
    scheduler: &Scheduler<'env>,
    local: &RefCell<Local<'env>>,
    owner: &Arc<()>,
    workers: usize,
) -> Option<Id> {
    let id = {
        let state = scheduler.lock();
        if state.gang.is_some() {
            return None;
        }
        state.graph.front_gang()?
    };
    let pending_width = match local.borrow_mut().jobs.get_mut(&id) {
        Some(Held::Gang(gang)) => gang.width.take().map(|f| (f, gang.accesses.clone())),
        _ => unreachable!("a gang node holds its gang"),
    };
    if let Some((width, accesses)) = pending_width {
        let computed = width(&Context {
            owner,
            accesses: &accesses,
        });
        if let Some(Held::Gang(gang)) = local.borrow_mut().jobs.get_mut(&id) {
            gang.computed = computed.clamp(1, workers);
        }
    }
    let computed = match local.borrow().jobs.get(&id) {
        Some(Held::Gang(gang)) => gang.computed,
        _ => unreachable!("a gang node holds its gang"),
    };
    // Rule G3: a gang that takes every worker waits for all earlier tasks.
    if computed == workers && !scheduler.lock().graph.oldest_outer(id) {
        return None;
    }
    Some(id)
}

fn take_gang<'env>(local: &RefCell<Local<'env>>, id: Id) -> Gang<'env> {
    let Some(Held::Gang(gang)) = local.borrow_mut().jobs.remove(&id) else {
        unreachable!("a gang node holds its gang");
    };
    gang
}

/// Hand a startable gang to the workers.
fn launch<'env>(
    scheduler: &Scheduler<'env>,
    local: &RefCell<Local<'env>>,
    owner: &Arc<()>,
    workers: usize,
) {
    let Some(id) = startable_gang(scheduler, local, owner, workers) else {
        return;
    };
    let gang = take_gang(local, id);
    let mut state = scheduler.lock();
    if state.panic.is_some() {
        return;
    }
    state.graph.launch_gang(id);
    state.gang = Some(Launched {
        id,
        body: gang.body,
        accesses: gang.accesses,
        width: gang.computed,
        joined: 0,
        left: 0,
        barrier: Arc::new(Barrier::new(gang.computed)),
    });
    scheduler.wake(&mut state);
}

/// In serial mode the coordinator is the gang's only member.
fn run_gang_inline<'env>(
    scheduler: &Scheduler<'env>,
    local: &RefCell<Local<'env>>,
    owner: &Arc<()>,
) -> bool {
    let Some(id) = startable_gang(scheduler, local, owner, 1) else {
        return false;
    };
    let gang = take_gang(local, id);
    scheduler.lock().graph.launch_gang(id);
    let barrier = Barrier::new(1);
    let others = || progress(scheduler, local, owner);
    let member = Member {
        index: 0,
        width: 1,
        context: Context {
            owner,
            accesses: &gang.accesses,
        },
        barrier: &barrier,
        route: Route::Inline {
            scheduler,
            others: &others,
        },
    };
    if let Err(panic) = catch_unwind(AssertUnwindSafe(|| (gang.body)(&member))) {
        scheduler.die(panic);
    }
    let mut state = scheduler.lock();
    state.graph.complete_job(id);
    state.stats.gangs += 1;
    scheduler.wake(&mut state);
    true
}

impl<'env> Flow<'_, 'env> {
    /// Non-blocking progress, also used between submissions.
    pub(crate) fn progress(&self) {
        // Nothing new starts once the run is cancelled.
        if self.scheduler.lock().panic.is_some() {
            self.scheduler.unwind();
        }
        progress(self.scheduler, self.local, self.owner);
        if !self.serial {
            launch(self.scheduler, self.local, self.owner, self.workers);
        }
    }

    /// Coordinate until `done`.
    pub(crate) fn pump(&mut self, done: impl Fn(&crate::graph::Graph<Job<'env>>) -> bool) {
        let scheduler = self.scheduler;
        loop {
            let seen = {
                let state = scheduler.lock();
                if state.panic.is_some() {
                    drop(state);
                    scheduler.unwind();
                }
                state.version
            };
            self.progress();
            let (claimed, idle) = {
                let mut state = scheduler.lock();
                if state.panic.is_some() {
                    continue;
                }
                if done(&state.graph) {
                    return;
                }
                let idle = state.gang.is_none() && self.local.borrow().active.is_empty();
                // With one rank, or when asked to, the coordinator also
                // computes normal tasks. It never takes a gang member.
                let kinds: &[Kind] =
                    if self.serial || self.coordinator_tasks || (idle && !scheduler.multi_rank) {
                        &[Kind::Expansion, Kind::High, Kind::Normal]
                    } else {
                        &[Kind::Expansion]
                    };
                (state.graph.claim(kinds), idle)
            };
            match claimed {
                Some((id, Job::Normal { accesses, task })) => {
                    scheduler.compute(id, self.owner, accesses, task, false);
                }
                Some((id, Job::Coordinator)) => self.run_expansion(id),
                None => {
                    if self.serial && run_gang_inline(scheduler, self.local, self.owner) {
                        continue;
                    }
                    if idle {
                        scheduler.sleep(seen);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
    }

    fn run_expansion(&mut self, id: Id) {
        let Some(Held::Expansion {
            inputs,
            scope,
            expand,
        }) = self.local.borrow_mut().jobs.remove(&id)
        else {
            unreachable!("an expansion node holds its closure");
        };
        let ctx = Context {
            owner: self.owner,
            accesses: &inputs,
        };
        let mut children = Flow {
            expansion: Some((id, &scope)),
            ..*self
        };
        match catch_unwind(AssertUnwindSafe(|| expand(&mut children, &ctx))) {
            Ok(()) => {
                let mut state = self.scheduler.lock();
                state.graph.complete_job(id);
                state.stats.expansions += 1;
                self.scheduler.wake(&mut state);
            }
            Err(panic) => self.scheduler.die(panic),
        }
    }
}

/// Run the submission closure and see the run through.
pub(crate) fn coordinate<'env>(
    scheduler: &Scheduler<'env>,
    owner: &Arc<()>,
    options: Options,
    width: usize,
    submit: impl FnOnce(&mut Flow<'_, 'env>),
) {
    scheduler.set_width(width);
    let local = RefCell::new(Local::default());
    let flow = &mut Flow {
        scheduler,
        owner,
        local: &local,
        expansion: None,
        limit: options.live_limit,
        serial: width == 1,
        coordinator_tasks: options.coordinator_tasks,
        workers: (width - 1).max(1),
    };
    let completed = catch_unwind(AssertUnwindSafe(|| {
        submit(flow);
        flow.pump(|graph| graph.outer_len() == 0);
    }));
    if let Err(panic) = completed {
        scheduler.cancel(panic);
        // Before anything in flight is dropped or a member is waited for.
        scheduler.escalate();
    }
    // Dropping what is in flight wakes the members waiting for a reply; it
    // must happen before the team is joined.
    let held = std::mem::take(&mut *local.borrow_mut());
    drop(held);
    scheduler.close();
}
