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

#![forbid(unsafe_code)]

mod chain;
mod coordinator;
mod gang;
mod graph;
mod pending;
mod scheduler;

pub use chain::{Chain, Use};
pub use gang::{Cancelled, Member};
pub use pending::{Fatal, Pending};

use coordinator::{Gang, Held, InFlight, coordinate};
use graph::{Accesses, Id, Kind, Mode};
use scheduler::{Job, Scheduler};
use send_wrapper::SendWrapper;
use std::cell::RefCell;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use threadteam::Exec;

/// Scheduling options. See the [crate example](crate).
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Run inline even when the executor offers more than one participant.
    pub serial: bool,
    /// Maximum number of unfinished outer tasks, including expansions. `None` is unlimited.
    pub live_limit: Option<NonZeroUsize>,
    /// More than one rank takes part. A panic or [`Fatal`] error then calls
    /// [`on_fatal`](Self::on_fatal) instead of unwinding.
    pub multi_rank: bool,
    /// Let the coordinator run normal tasks as well when more than one rank
    /// takes part. Off by default: the coordinator then only submits, expands
    /// and drives communication. The coordinator never joins a gang, and it
    /// does not poll MPI while a task runs.
    pub coordinator_tasks: bool,
    /// Called on the coordinator, with a description, when a run of several
    /// ranks cannot continue. It must end the whole job (with MPI, call
    /// `MPI_Abort`). `None` aborts the process.
    pub on_fatal: Option<fn(&str) -> !>,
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
    /// Number of communication tasks completed.
    pub comms: usize,
    /// Number of gang tasks completed.
    pub gangs: usize,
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

/// Run a program on the caller's executor and join all tasks and operations
/// before returning. Closures may borrow caller data; the coordinator is the
/// calling thread, so `submit` and what it captures need not be `Send`.
///
/// # Panics
/// With one rank, resumes the first recorded panic (a [`Fatal`] error is a panic
/// with that payload) after stopping new work and joining the team. A panic
/// escaping a task or expansion cancels the run even if the submission closure
/// catches the resulting unwind. With [`Options::multi_rank`],
/// [`Options::on_fatal`] is called instead.
///
/// See the [crate example](crate).
pub fn run<'env>(
    exec: &mut Exec<'_>,
    options: Options,
    submit: impl FnOnce(&mut Flow<'_, 'env>) + 'env,
) -> Stats {
    let scheduler = Scheduler::new(&options);
    let owner = Arc::new(());
    let mut submit = Some(submit);
    if !options.serial && exec.budget().get() > 1 {
        let result = exec.team(|team| {
            let width = team.size().get();
            // The leader is the calling thread; the wrapper checks that.
            let submit = std::sync::Mutex::new(submit.take().map(SendWrapper::new));
            team.run(|index, _| {
                if index == 0 {
                    let submit = submit.lock().unwrap().take().unwrap().take();
                    coordinate(&scheduler, &owner, options, width, submit);
                } else {
                    scheduler.work(&owner);
                }
            });
        });
        if result.is_ok() {
            return scheduler.finish(false);
        }
        // A refused team has not run the closure, so `submit` is still here.
        coordinate(&scheduler, &owner, options, 1, submit.unwrap());
        return scheduler.finish(true);
    }
    coordinate(&scheduler, &owner, options, 1, submit.unwrap());
    scheduler.finish(false)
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
    target: Target,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    Data,
    Chain,
}

/// Which chain accesses a kind of submission may declare.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Chains {
    Rejected,
    Scope,
    Exclusive,
}

impl<T> Data<T> {
    /// Declare shared access to this datum. See the [crate example](crate).
    pub fn read(&self) -> Access<'_> {
        Access {
            id: self.id,
            owner: &self.owner,
            write: false,
            target: Target::Data,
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
    fn check_chain<C>(&self, chain: &Chain<C>) {
        assert!(
            Arc::ptr_eq(self.owner, &chain.owner),
            "chain belongs to a different run"
        );
        assert!(
            self.accesses.contains_key(&chain.id),
            "gang did not declare this chain"
        );
    }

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
    local: &'a RefCell<coordinator::Local<'env>>,
    expansion: Option<(Id, &'a Accesses)>,
    limit: Option<NonZeroUsize>,
    serial: bool,
    coordinator_tasks: bool,
    workers: usize,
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

    fn accesses(&self, accesses: &[Access<'_>], read_only: bool, chains: Chains) -> Accesses {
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
            if access.target == Target::Chain {
                assert!(chains != Chains::Rejected, "chain not allowed here");
                assert!(
                    chains != Chains::Exclusive || access.write,
                    "a gang holds its chains exclusively"
                );
            }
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

    fn submit(
        &mut self,
        accesses: Accesses,
        early: Vec<Id>,
        kind: Kind,
        job: Job<'env>,
        held: Option<Held<'env>>,
    ) {
        let parent = self.expansion.map(|(id, _)| id);
        // Rule G5: the limit never holds back the children of an expansion.
        if parent.is_none()
            && let Some(limit) = self.limit
        {
            self.pump(|graph| graph.outer_len() < limit.get());
        }
        let id = self.scheduler.insert(parent, accesses, early, kind, job);
        if let Some(held) = held {
            self.local.borrow_mut().jobs.insert(id, held);
        }
        if !self.serial {
            self.progress();
        } else if parent.is_none() {
            // Operations may stay in flight; computation runs at submission.
            self.pump(|graph| graph.compute == 0);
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
        let accesses = self.accesses(accesses, false, Chains::Rejected);
        let kind = match priority {
            Priority::High => Kind::High,
            Priority::Normal => Kind::Normal,
        };
        self.submit(
            accesses.clone(),
            Vec::new(),
            kind,
            Job::Normal {
                accesses,
                task: Box::new(task),
            },
            None,
        );
    }

    /// Give the run a communicator. Communication tasks and gangs use it through
    /// the returned chain. The coordinator owns it until the run ends, so it
    /// need not be `Send` or `Sync`.
    ///
    /// # Panics
    /// Panics inside an expansion. See [`comm`](Self::comm).
    pub fn chain<C: 'env>(&mut self, comm: C) -> Chain<C> {
        assert!(
            self.expansion.is_none(),
            "chain is only available in outer submission"
        );
        let comm = Arc::new(SendWrapper::new(comm));
        let chain = Chain {
            id: self.scheduler.datum_id(),
            owner: self.owner.clone(),
            comm: Arc::downgrade(&comm),
        };
        self.scheduler.keep(Box::new(comm));
        chain
    }

    /// Submit a communication task.
    ///
    /// Once the declared data are free and earlier uses of the chain allow it,
    /// the coordinator calls `start`, which must only start a nonblocking
    /// operation (rule G1) and return it; the operation owns its buffers. The
    /// chain is released at that point. When the operation has completed, the
    /// coordinator calls `finish`, for example to copy a received buffer into a
    /// tile; the data stay reserved until then.
    ///
    /// In serial mode the operation may still be in flight when this returns.
    ///
    /// # Panics
    /// Panics for a foreign chain or datum, or access outside the enclosing
    /// expansion's scope.
    ///
    /// # Examples
    /// ```
    /// use dlinalg_flow::{run, Fatal, Options, Pending, Use};
    /// struct Sent(u32);
    /// impl Pending for Sent {
    ///     fn poll(&mut self) -> Result<bool, Fatal> {
    ///         Ok(true)
    ///     }
    /// }
    /// run(&mut threadteam::Exec::serial(), Options::default(), |f| {
    ///     let row = f.chain(10); // stands for a communicator
    ///     let x = f.register(1);
    ///     let (input, output) = (x.clone(), x.clone());
    ///     f.comm(
    ///         &row,
    ///         Use::Exclusive,
    ///         &[x.write()],
    ///         move |offset, ctx| Ok(Sent(*ctx.read(&input) + offset)),
    ///         move |sent, ctx| *ctx.write(&output) = sent.0,
    ///     );
    ///     assert_eq!(*f.wait(&x), 11);
    /// });
    /// ```
    pub fn comm<C: 'env, P: Pending + 'env>(
        &mut self,
        chain: &Chain<C>,
        mode: Use,
        accesses: &[Access<'_>],
        start: impl FnOnce(&C, &Context<'_>) -> Result<P, Fatal> + 'env,
        finish: impl FnOnce(P, &Context<'_>) + 'env,
    ) {
        let data = self.accesses(accesses, false, Chains::Rejected);
        let mut reservation = data.clone();
        let chain_access = match mode {
            Use::Exclusive => chain.exclusive(),
            Use::Shared => chain.shared(),
        };
        reservation.extend(self.accesses(&[chain_access], false, Chains::Scope));
        let communicator = Chain::communicator(&chain.comm);
        let start: coordinator::Start<'env> = Box::new(move |owner| {
            let pending = start(
                &communicator,
                &Context {
                    owner,
                    accesses: &data,
                },
            )?;
            Ok(Box::new(Operation {
                pending,
                finish,
                accesses: data,
            }))
        });
        self.submit(
            reservation,
            vec![chain.id],
            Kind::Comm,
            Job::Coordinator,
            Some(Held::Comm(start)),
        );
    }

    /// Submit a gang task: `body` runs on several workers at once, which share a
    /// barrier and can ask the coordinator to communicate
    /// ([`Member::comm`]).
    ///
    /// `width` is called by the coordinator when the gang starts and may depend
    /// on the declared data. It is clamped to the number of workers, and is one
    /// in serial mode, so the body must work at any width. Gangs run one at a
    /// time and in program order. Chains are declared with
    /// [`Chain::exclusive`] and held until every member has returned.
    ///
    /// # Panics
    /// Panics inside an expansion, for foreign data or chains, or for a shared
    /// chain.
    ///
    /// # Examples
    /// ```
    /// # use dlinalg_flow::{run, Options};
    /// run(&mut threadteam::Exec::serial(), Options::default(), |f| {
    ///     let x = f.register(0);
    ///     let tile = x.clone();
    ///     f.gang(&[x.write()], |_| 4, move |member| {
    ///         if member.index() == 0 {
    ///             *member.write(&tile) = member.width();
    ///         }
    ///     });
    ///     assert_eq!(*f.wait(&x), 1); // serial mode
    /// });
    /// ```
    pub fn gang(
        &mut self,
        accesses: &[Access<'_>],
        width: impl FnOnce(&Context<'_>) -> usize + 'env,
        body: impl Fn(&Member<'_, 'env>) + Send + Sync + 'env,
    ) {
        assert!(
            self.expansion.is_none(),
            "gang is only available in outer submission"
        );
        let accesses = self.accesses(accesses, false, Chains::Exclusive);
        let gang = Gang {
            accesses: Arc::new(accesses.clone()),
            width: Some(Box::new(width)),
            computed: 1,
            body: Arc::new(body),
        };
        self.submit(
            accesses,
            Vec::new(),
            Kind::Gang,
            Job::Coordinator,
            Some(Held::Gang(gang)),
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
        expand: impl FnOnce(&mut Flow<'_, 'env>, &Context<'_>) + 'env,
    ) {
        let inputs = self.accesses(inputs, true, Chains::Rejected);
        let scope = self.accesses(scope, false, Chains::Scope);
        let mut reservation = inputs.clone();
        reservation.extend(scope.iter().map(|(&id, &mode)| (id, mode)));
        // A child could write an input while the expansion still holds a read guard.
        // Children are enabled only when the expansion closure returns.
        self.submit(
            reservation,
            Vec::new(),
            Kind::Expansion,
            Job::Coordinator,
            Some(Held::Expansion {
                inputs,
                scope,
                expand: Box::new(expand),
            }),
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
        self.pump(|graph| graph.writer(data.id).is_none());
        data.value.try_read().expect("waited for all writers")
    }
}

/// A communication task's operation in flight.
struct Operation<P, F> {
    pending: P,
    finish: F,
    accesses: Accesses,
}

impl<'env, P: Pending, F: FnOnce(P, &Context<'_>)> InFlight<'env> for Operation<P, F> {
    fn poll(&mut self) -> Result<bool, Fatal> {
        self.pending.poll()
    }

    fn finish(self: Box<Self>, owner: &Arc<()>) {
        (self.finish)(
            self.pending,
            &Context {
                owner,
                accesses: &self.accesses,
            },
        );
    }
}
