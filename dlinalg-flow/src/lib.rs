//! Task executor for tiled dense linear algebra.
//!
//! ```
//! use dlinalg_flow::{Options, Priority, run};
//! let mut answer = 0;
//! run(&mut threadteam::Exec::serial(), Options::default(), |flow| {
//!     let tile = flow.register(1);
//!     let output = tile.clone();
//!     flow.task(Priority::Normal, &[tile.write()], move |ctx| *ctx.write(&output) += 41);
//!     answer = *flow.wait(&tile);
//! });
//! assert_eq!(answer, 42);
//! ```

mod graph;
mod pending;
mod scheduler;

pub use pending::{Fatal, Pending};

use graph::{Accesses, Id, Mode};
use scheduler::{Job, Scheduler};
use std::fmt;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use threadteam::Exec;

/// Scheduling options. See the [crate example](crate).
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Run inline even when the executor offers more than one participant.
    pub serial: bool,
    /// Maximum number of unfinished outer tasks, including expansions. `None` is unlimited.
    pub live_limit: Option<NonZeroUsize>,
}

/// Local execution counts. See the [crate example](crate).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Number of team participants; one in serial mode.
    pub participants: usize,
    /// Whether threadteam refused the team and execution fell back to serial.
    pub team_refused: bool,
    /// Number of normal tasks completed by all participants.
    pub tasks: usize,
    /// Number of expansion closures executed.
    pub expansions: usize,
    /// High-water mark of unfinished outer tasks.
    pub peak_outer: usize,
}

/// Choice among ready normal tasks. See the [crate example](crate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    /// Preferred over ready normal-priority tasks.
    High,
    /// Default scheduling priority.
    Normal,
}

/// Run a program on the caller's executor and join all tasks before returning.
/// Closures may borrow caller data; the coordinator is the calling thread.
///
/// # Panics
/// Resumes the first recorded panic after stopping new work and joining the team.
/// A panic escaping a task or expansion cancels the run even if the submission
/// closure catches the resulting unwind.
///
/// See the [crate example](crate).
pub fn run<'env>(
    exec: &mut Exec<'_>,
    options: Options,
    submit: impl FnOnce(&mut Flow<'_, 'env>) + Send + 'env,
) -> Stats {
    let scheduler = Scheduler::default();
    let owner = Arc::new(());
    let mut submit = Some(submit);
    if !options.serial && exec.budget().get() > 1 {
        let result = exec.team(|team| {
            let width = team.size().get();
            let submit = std::sync::Mutex::new(submit.take());
            team.run(|index, _| {
                if index == 0 {
                    let submit = submit.lock().unwrap().take().unwrap();
                    coordinate(&scheduler, &owner, options, width, submit);
                } else {
                    scheduler.work(&owner);
                }
            });
        });
        if result.is_ok() {
            return scheduler.finish(false);
        }
        coordinate(&scheduler, &owner, options, 1, submit.unwrap());
        return scheduler.finish(true);
    }
    coordinate(&scheduler, &owner, options, 1, submit.unwrap());
    scheduler.finish(false)
}

fn coordinate<'env>(
    scheduler: &Scheduler<'env>,
    owner: &Arc<()>,
    options: Options,
    width: usize,
    submit: impl FnOnce(&mut Flow<'_, 'env>),
) {
    scheduler.set_width(width);
    let flow = &mut Flow {
        scheduler,
        owner,
        expansion: None,
        limit: options.live_limit,
        serial: width == 1,
    };
    let completed = catch_unwind(AssertUnwindSafe(|| {
        submit(flow);
        scheduler.pump(flow, |graph| graph.outer == 0);
    }));
    if let Err(panic) = completed {
        scheduler.cancel(panic);
    }
    scheduler.close();
}

/// A typed handle to registered data. Clone it to move it into closures.
/// See the [crate example](crate).
pub struct Data<T> {
    id: Id,
    owner: Arc<()>,
    value: Arc<RwLock<T>>,
}

impl<T> fmt::Debug for Data<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Data")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl<T> Clone for Data<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            owner: self.owner.clone(),
            value: self.value.clone(),
        }
    }
}

/// A type-erased access declaration; construct with [`Data::read`] or [`Data::write`].
/// See the [crate example](crate).
#[derive(Debug, Clone)]
pub struct Access<'a> {
    id: Id,
    owner: &'a Arc<()>,
    write: bool,
}

impl<T> Data<T> {
    /// Declare shared access to this datum. See the [crate example](crate).
    pub fn read(&self) -> Access<'_> {
        Access {
            id: self.id,
            owner: &self.owner,
            write: false,
        }
    }

    /// Declare exclusive access to this datum. See the [crate example](crate).
    pub fn write(&self) -> Access<'_> {
        Access {
            write: true,
            ..self.read()
        }
    }
}

/// The declared data access of a running task (or the read-only inputs of an expansion).
/// See the [crate example](crate).
pub struct Context<'a> {
    owner: &'a Arc<()>,
    accesses: &'a Accesses,
}

impl fmt::Debug for Context<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("access_count", &self.accesses.len())
            .finish_non_exhaustive()
    }
}

impl Context<'_> {
    fn check<T>(&self, data: &Data<T>, needed: Mode) {
        assert!(
            Arc::ptr_eq(self.owner, &data.owner),
            "datum belongs to a different run"
        );
        assert!(
            self.accesses
                .get(&data.id)
                .is_some_and(|&mode| mode >= needed),
            "task did not declare this access"
        );
    }

    /// Borrow a declared input, including a datum declared writable by a normal task.
    ///
    /// # Panics
    /// Panics for undeclared or foreign data, or if an exclusive guard is already held.
    /// See the [crate example](crate).
    pub fn read<'a, T>(&'a self, data: &'a Data<T>) -> RwLockReadGuard<'a, T> {
        self.check(data, Mode::Read);
        data.value.try_read().expect("declared read must not block")
    }

    /// Borrow a datum declared writable by this task.
    ///
    /// # Panics
    /// Panics for undeclared, read-only or foreign data, or if a guard is already held.
    /// See the [crate example](crate).
    pub fn write<'a, T>(&'a self, data: &'a Data<T>) -> RwLockWriteGuard<'a, T> {
        self.check(data, Mode::Write);
        data.value
            .try_write()
            .expect("declared write must not block")
    }
}

/// Coordinator's submission interface. See the [crate example](crate).
pub struct Flow<'a, 'env> {
    scheduler: &'a Scheduler<'env>,
    owner: &'a Arc<()>,
    expansion: Option<(Id, &'a Accesses)>,
    limit: Option<NonZeroUsize>,
    serial: bool,
}

impl fmt::Debug for Flow<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Flow")
            .field("in_expansion", &self.expansion.is_some())
            .finish_non_exhaustive()
    }
}

impl<'env> Flow<'_, 'env> {
    /// Register data for this run. Expansion children use data in their enclosing scope.
    ///
    /// # Panics
    /// Panics inside an expansion. See the [crate example](crate).
    pub fn register<T: Send + Sync + 'env>(&mut self, value: T) -> Data<T> {
        assert!(
            self.expansion.is_none(),
            "register is only available in outer submission"
        );
        Data {
            id: self.scheduler.datum_id(),
            owner: self.owner.clone(),
            value: Arc::new(RwLock::new(value)),
        }
    }

    fn accesses(&self, accesses: &[Access<'_>], read_only: bool) -> Accesses {
        let mut normalized = Accesses::new();
        for access in accesses {
            assert!(
                Arc::ptr_eq(self.owner, access.owner),
                "datum belongs to a different run"
            );
            assert!(
                !read_only || !access.write,
                "expansion inputs must be reads"
            );
            let mode = if access.write {
                Mode::Write
            } else {
                Mode::Read
            };
            if let Some((_, scope)) = self.expansion {
                assert!(
                    scope
                        .get(&access.id)
                        .is_some_and(|&allowed| allowed >= mode),
                    "access outside expansion scope"
                );
            }
            normalized
                .entry(access.id)
                .and_modify(|m| *m = (*m).max(mode))
                .or_insert(mode);
        }
        normalized
    }

    fn submit(&mut self, accesses: Accesses, lane: usize, job: Job<'env>) {
        let parent = self.expansion.map(|(id, _)| id);
        if parent.is_none()
            && let Some(limit) = self.limit
        {
            self.scheduler.pump(self, |graph| graph.outer < limit.get());
        }
        self.scheduler.insert(parent, accesses, lane, job);
        if parent.is_none() && self.serial {
            self.scheduler.pump(self, |graph| graph.outer == 0);
        }
    }

    /// Submit a normal task. Repeated declarations are combined, with write taking precedence.
    ///
    /// # Panics
    /// Panics for foreign data or access outside the enclosing expansion's scope.
    /// See the [crate example](crate).
    pub fn task(
        &mut self,
        priority: Priority,
        accesses: &[Access<'_>],
        task: impl FnOnce(&Context<'_>) + Send + 'env,
    ) {
        let accesses = self.accesses(accesses, false);
        let lane = match priority {
            Priority::High => 1,
            Priority::Normal => 2,
        };
        self.submit(
            accesses.clone(),
            lane,
            Job::Normal {
                accesses,
                task: Box::new(task),
            },
        );
    }

    /// Reserve a position, then run a coordinator closure that submits child tasks.
    /// Inputs are readable by the closure; children can only access `scope`.
    /// The reservation is held until every descendant finishes. Earlier conflicting
    /// accesses on any reserved datum finish before the expansion opens.
    ///
    /// # Panics
    /// Panics for write inputs, foreign data or access outside the enclosing scope.
    ///
    /// # Examples
    /// ```
    /// # use dlinalg_flow::{run, Options, Priority};
    /// run(&mut threadteam::Exec::serial(), Options::default(), |f| {
    ///     let n = f.register(3);
    ///     let x = f.register(0);
    ///     let (input, output) = (n.clone(), x.clone());
    ///     f.expand(&[n.read()], &[x.write()], move |children, ctx| {
    ///         let count = *ctx.read(&input);
    ///         let tile = output.clone();
    ///         children.task(Priority::Normal, &[output.write()], move |ctx| *ctx.write(&tile) = count);
    ///     });
    ///     assert_eq!(*f.wait(&x), 3);
    /// });
    /// ```
    pub fn expand(
        &mut self,
        inputs: &[Access<'_>],
        scope: &[Access<'_>],
        expand: impl FnOnce(&mut Flow<'_, 'env>, &Context<'_>) + Send + 'env,
    ) {
        let inputs = self.accesses(inputs, true);
        let scope = self.accesses(scope, false);
        let mut reservation = inputs.clone();
        reservation.extend(scope.iter().map(|(&id, &mode)| (id, mode)));
        // A child could write an input while the expansion still holds a read guard.
        // Children are enabled only when the expansion closure returns.
        self.submit(
            reservation,
            0,
            Job::Expansion {
                inputs,
                scope,
                expand: Box::new(expand),
            },
        );
    }

    /// Wait for preceding writes to a datum, making progress on runnable work meanwhile.
    ///
    /// # Panics
    /// Panics for foreign data or use inside an expansion. See the [crate example](crate).
    pub fn wait<'a, T>(&'a mut self, data: &'a Data<T>) -> RwLockReadGuard<'a, T> {
        assert!(
            self.expansion.is_none(),
            "wait is only available in outer submission"
        );
        assert!(
            Arc::ptr_eq(self.owner, &data.owner),
            "datum belongs to a different run"
        );
        self.scheduler
            .pump(self, |graph| graph.writer(data.id).is_none());
        data.value.try_read().expect("waited for all writers")
    }
}
