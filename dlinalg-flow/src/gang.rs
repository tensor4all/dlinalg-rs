//! Gang tasks: the barrier and the members' view.

use crate::coordinator::{InFlight, Request};
use crate::graph::Id;
use crate::scheduler::Scheduler;
use crate::{Chain, Context, Data, Fatal, Pending};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLockReadGuard, RwLockWriteGuard, mpsc};

/// The run is being cancelled. A gang member that sees this should return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the run was cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Polls of the generation counter before a waiting member sleeps.
const SPINS: usize = 2000;

/// A reusable barrier for the members of one gang, released by cancellation.
pub(crate) struct Barrier {
    width: usize,
    arrived: Mutex<usize>,
    changed: Condvar,
    generation: AtomicUsize,
    cancelled: AtomicBool,
}

impl Barrier {
    pub(crate) fn new(width: usize) -> Self {
        Self {
            width,
            arrived: Mutex::new(0),
            changed: Condvar::new(),
            generation: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
        }
    }

    pub(crate) fn wait(&self) -> Result<(), Cancelled> {
        let mut arrived = self.arrived.lock().unwrap();
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Cancelled);
        }
        let generation = self.generation.load(Ordering::Acquire);
        *arrived += 1;
        if *arrived == self.width {
            *arrived = 0;
            self.generation.fetch_add(1, Ordering::Release);
            self.changed.notify_all();
            return Ok(());
        }
        drop(arrived);
        let waiting = || {
            self.generation.load(Ordering::Acquire) == generation
                && !self.cancelled.load(Ordering::Acquire)
        };
        for _ in 0..SPINS {
            if !waiting() {
                break;
            }
            std::hint::spin_loop();
        }
        let mut arrived = self.arrived.lock().unwrap();
        while waiting() {
            arrived = self.changed.wait(arrived).unwrap();
        }
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Cancelled);
        }
        Ok(())
    }

    pub(crate) fn cancel(&self) {
        let _arrived = self.arrived.lock().unwrap();
        self.cancelled.store(true, Ordering::Release);
        self.changed.notify_all();
    }
}

pub(crate) type Body<'env> = Arc<dyn Fn(&Member<'_, 'env>) + Send + Sync + 'env>;

/// The launched gang, shared between the coordinator and the workers.
pub(crate) struct Launched<'env> {
    pub(crate) id: Id,
    pub(crate) body: Body<'env>,
    pub(crate) accesses: Arc<crate::graph::Accesses>,
    pub(crate) width: usize,
    /// Workers that have taken a lane.
    pub(crate) joined: usize,
    /// Members that have returned.
    pub(crate) left: usize,
    pub(crate) barrier: Arc<Barrier>,
}

/// How a member's requests reach the coordinator.
pub(crate) enum Route<'a, 'env> {
    /// The member is a worker: queue the request and wait for the reply.
    Queue(&'a Scheduler<'env>),
    /// The member is the coordinator (serial mode): drive it here, calling
    /// `others` to keep every other operation progressing.
    Inline {
        scheduler: &'a Scheduler<'env>,
        others: &'a dyn Fn(),
    },
}

/// One participant of a running gang; see [`Flow::gang`](crate::Flow::gang).
///
/// Dereferences nothing by itself: use [`read`](Self::read) and
/// [`write`](Self::write) for the data the gang declared. Release all guards
/// before [`barrier`](Self::barrier) if another member needs the datum after it.
pub struct Member<'a, 'env> {
    pub(crate) index: usize,
    pub(crate) width: usize,
    pub(crate) context: Context<'a>,
    pub(crate) barrier: &'a Barrier,
    pub(crate) route: Route<'a, 'env>,
}

impl fmt::Debug for Member<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Member")
            .field("index", &self.index)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

struct Reply<P, F, R> {
    pending: P,
    finish: F,
    reply: mpsc::Sender<R>,
}

impl<'env, P: Pending, F: FnOnce(P) -> R, R> InFlight<'env> for Reply<P, F, R> {
    fn poll(&mut self) -> Result<bool, Fatal> {
        self.pending.poll()
    }

    fn finish(self: Box<Self>, _: &Arc<()>) {
        // The member only goes away without receiving when the run is cancelled.
        let _ = self.reply.send((self.finish)(self.pending));
    }
}

impl<'env> Member<'_, 'env> {
    /// Position of this member, from zero to `width() - 1`.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Number of members of this gang.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Borrow a datum declared by the gang.
    ///
    /// # Panics
    /// As [`Context::read`].
    pub fn read<'b, T>(&'b self, data: &'b Data<T>) -> RwLockReadGuard<'b, T> {
        self.context.read(data)
    }

    /// Borrow a datum declared writable by the gang. Only one member may hold it
    /// at a time.
    ///
    /// # Panics
    /// As [`Context::write`].
    pub fn write<'b, T>(&'b self, data: &'b Data<T>) -> RwLockWriteGuard<'b, T> {
        self.context.write(data)
    }

    /// Wait for all members.
    ///
    /// # Errors
    /// Returns [`Cancelled`] when the run is cancelled; return from the body.
    pub fn barrier(&self) -> Result<(), Cancelled> {
        self.barrier.wait()
    }

    /// Run one operation on the coordinator and wait for its completion.
    ///
    /// `start` runs on the coordinator with the communicator and returns the
    /// operation, which owns its buffers; `finish` turns the completed
    /// operation back into what the member gets, typically the buffer. Move a
    /// buffer into `start` and return it from `finish` to lend it without a
    /// copy. Only the member that calls this waits; use [`barrier`](Self::barrier)
    /// to hold the others.
    ///
    /// # Errors
    /// Returns [`Cancelled`] when the run is cancelled.
    ///
    /// # Panics
    /// Panics if the gang did not declare the chain.
    ///
    /// ```
    /// # use dlinalg_flow::{run, Fatal, Options, Pending};
    /// struct Done(Vec<u32>);
    /// impl Pending for Done {
    ///     fn poll(&mut self) -> Result<bool, Fatal> {
    ///         Ok(true)
    ///     }
    /// }
    /// run(&mut threadteam::Exec::serial(), Options::default(), |f| {
    ///     let row = f.chain(());
    ///     let chain = row.clone();
    ///     f.gang(&[row.exclusive()], |_| 1, move |member| {
    ///         let buffer = vec![1, 2];
    ///         let buffer = member.comm(&chain, |_| Ok(Done(buffer)), |done| done.0);
    ///         assert_eq!(buffer, Ok(vec![1, 2]));
    ///     });
    /// });
    /// ```
    pub fn comm<C, P, R>(
        &self,
        chain: &Chain<C>,
        start: impl FnOnce(&C) -> Result<P, Fatal> + Send + 'env,
        finish: impl FnOnce(P) -> R + Send + 'env,
    ) -> Result<R, Cancelled>
    where
        C: 'env,
        P: Pending + 'env,
        R: Send + 'env,
    {
        self.context.check_chain(chain);
        match self.route {
            Route::Queue(scheduler) => {
                let (reply, completed) = mpsc::channel();
                let comm = chain.comm.clone();
                let request: Request<'env> = Box::new(move || {
                    let pending = start(&Chain::communicator(&comm))?;
                    Ok(Box::new(Reply {
                        pending,
                        finish,
                        reply,
                    }))
                });
                scheduler.request(request)?;
                completed.recv().map_err(|_| Cancelled)
            }
            Route::Inline { scheduler, others } => {
                let mut pending = match start(&Chain::communicator(&chain.comm)) {
                    Ok(pending) => pending,
                    Err(error) => scheduler.die(Box::new(error)),
                };
                // Keep the operation alive until cancellation and fatal escalation.
                let completed = catch_unwind(AssertUnwindSafe(|| {
                    while !pending.poll()? {
                        others();
                        std::thread::yield_now();
                    }
                    Ok::<(), Fatal>(())
                }));
                match completed {
                    Ok(Ok(())) => Ok(finish(pending)),
                    Ok(Err(error)) => scheduler.die(Box::new(error)),
                    Err(panic) => scheduler.die(panic),
                }
            }
        }
    }
}
