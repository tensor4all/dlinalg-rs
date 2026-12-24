// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Grid adapted from DLA-Future include/dlaf/communication/communicator_grid.h at 09fe442.
//! Coordinator-only MPI communicators and owned nonblocking requests.

use std::{ffi::c_void, marker::PhantomData, ptr, rc::Rc};

use dlinalg_flow::{Chain, Fatal, Flow, Options, Pending};
use mpi::{
    collective::SystemOperation,
    datatype::SystemDatatype,
    environment::{Threading, Universe},
    ffi,
    topology::{Color, Communicator as _, SimpleCommunicator},
    traits::*,
};

fn check(code: i32, call: &str) -> Result<(), Fatal> {
    if code == ffi::MPI_SUCCESS as i32 {
        Ok(())
    } else {
        Err(Fatal::new(format!("{call} failed (MPI error {code})")))
    }
}

fn on_fatal(message: &str) -> ! {
    eprintln!("dlinalg: {message}");
    if mpi::environment::is_initialized()
        && !mpi::environment::is_finalized()
        && is_main_thread().unwrap_or(false)
    {
        SimpleCommunicator::world().abort(1);
    }
    std::process::abort()
}

fn is_main_thread() -> Result<bool, Fatal> {
    let mut main = 0;
    // SAFETY: callers check MPI liveness. This query is expressly permitted
    // on any thread, even under MPI_THREAD_FUNNELED.
    check(
        unsafe { ffi::MPI_Is_thread_main(&mut main) },
        "MPI_Is_thread_main",
    )?;
    Ok(main != 0)
}

/// A row-major process grid spanning `MPI_COMM_WORLD`.
pub struct Grid<'mpi> {
    universe: &'mpi Universe,
    row: SimpleCommunicator,
    col: SimpleCommunicator,
    world: SimpleCommunicator,
    shape: (i32, i32),
    coords: (i32, i32),
    tag_ub: i32,
    _local: PhantomData<Rc<()>>,
}

/// Independently ordered MPI chains, with a separate communicator per pipeline.
pub struct Pipelines<'mpi> {
    /// Along each process row, indexed by pipeline number.
    pub row: Vec<Chain<Communicator<'mpi>>>,
    /// Along each process column, indexed by pipeline number.
    pub col: Vec<Chain<Communicator<'mpi>>>,
    /// Across the full grid, indexed by pipeline number.
    pub full: Vec<Chain<Communicator<'mpi>>>,
}

impl<'mpi> Grid<'mpi> {
    /// Construct the grid collectively, with identical dimensions on all ranks.
    ///
    /// # Errors
    /// Returns an error for insufficient MPI thread support, a caller other
    /// than the initializing thread, an invalid shape, or an MPI query failure.
    pub fn new(universe: &'mpi Universe, rows: i32, cols: i32) -> Result<Self, Fatal> {
        if !is_main_thread()? || mpi::environment::threading_support() < Threading::Funneled {
            return Err(Fatal::new(
                "MPI grid requires the initializing thread and MPI_THREAD_FUNNELED",
            ));
        }
        let world = universe.world();
        if rows <= 0 || cols <= 0 || rows.checked_mul(cols) != Some(world.size()) {
            return Err(Fatal::new(
                "grid dimensions must be positive and multiply to world size",
            ));
        }
        let mut value: *const i32 = ptr::null();
        let mut present = 0;
        // SAFETY: MPI_TAG_UB on WORLD returns a pointer to an integer attribute.
        let tag_ub = unsafe {
            check(
                ffi::MPI_Comm_get_attr(
                    world.as_raw(),
                    ffi::MPI_TAG_UB as i32,
                    (&mut value as *mut *const i32).cast::<c_void>(),
                    &mut present,
                ),
                "MPI_Comm_get_attr",
            )?;
            if present == 0 || value.is_null() {
                return Err(Fatal::new("MPI_TAG_UB is missing on MPI_COMM_WORLD"));
            }
            *value
        };
        let (r, c) = (world.rank() / cols, world.rank() % cols);
        let row = world
            .split_by_color_with_key(Color::with_value(r), c)
            .expect("row member");
        let col = world
            .split_by_color_with_key(Color::with_value(c), r)
            .expect("column member");
        Ok(Self {
            universe,
            row,
            col,
            world,
            shape: (rows, cols),
            coords: (r, c),
            tag_ub,
            _local: PhantomData,
        })
    }

    /// Grid dimensions, `(rows, columns)`.
    pub fn shape(&self) -> (i32, i32) {
        self.shape
    }

    /// Zero-based `(row, column)` coordinates of this rank.
    pub fn coords(&self) -> (i32, i32) {
        self.coords
    }

    /// Largest point-to-point MPI tag permitted on `MPI_COMM_WORLD`, queried
    /// once via `MPI_Comm_get_attr(MPI_TAG_UB)` when constructing the grid.
    pub fn tag_upper_bound(&self) -> i32 {
        self.tag_ub
    }

    /// Coordinate a fallible collective step across all ranks of the grid.
    ///
    /// If any rank passes `Err`, every rank returns `Err` (preserving its own
    /// error, or reporting a peer failure if it succeeded locally), so no peer
    /// enters subsequent collectives alone.
    ///
    /// # Errors
    /// Returns the local error if `local` is `Err`, or a peer-failure error if
    /// another rank passed `Err`.
    pub fn coordinate_result<T>(&self, local: Result<T, Fatal>) -> Result<T, Fatal> {
        if self.world.size() <= 1 {
            return local;
        }
        let local_failed = u8::from(local.is_err());
        let mut any_failed = 0_u8;
        self.world
            .all_reduce_into(&local_failed, &mut any_failed, SystemOperation::max());
        match local {
            Err(error) => Err(error),
            Ok(_) if any_failed != 0 => Err(Fatal::new("collective setup failed on a peer rank")),
            Ok(value) => Ok(value),
        }
    }

    /// Configure Flow to abort the MPI world on multi-rank fatal errors.
    pub fn flow_options(&self, mut options: Options) -> Options {
        options.multi_rank = self.shape != (1, 1);
        options.on_fatal = Some(on_fatal);
        options
    }

    fn duplicate_with_errors_return(
        base: &SimpleCommunicator,
        count: usize,
        first_error: &mut Option<Fatal>,
    ) -> Vec<SimpleCommunicator> {
        (0..count)
            .map(|_| {
                let comm = base.duplicate();
                // SAFETY: valid duplicate; set its local error policy before use.
                if let Err(err) = check(
                    unsafe {
                        ffi::MPI_Comm_set_errhandler(comm.as_raw(), ffi::RSMPI_ERRORS_RETURN_fn())
                    },
                    "MPI_Comm_set_errhandler",
                ) && first_error.is_none()
                {
                    *first_error = Some(err);
                }
                comm
            })
            .collect()
    }

    fn coordinate_pipeline_count(&self, count: usize) -> Result<(), Fatal> {
        let local_count = i64::try_from(count).unwrap_or(-1);
        if self.world.size() > 1 {
            let local_bounds = [local_count, local_count.saturating_neg()];
            let mut global_bounds = [0_i64; 2];
            self.world.all_reduce_into(
                &local_bounds[..],
                &mut global_bounds[..],
                SystemOperation::max(),
            );
            let max_count = global_bounds[0];
            let min_count = -global_bounds[1];
            if count == 0 {
                return Err(Fatal::new("at least one MPI pipeline is required"));
            }
            if local_count < 0 {
                return Err(Fatal::new("MPI pipeline count exceeds i64::MAX"));
            }
            if min_count <= 0 || min_count != max_count {
                return Err(Fatal::new(
                    "MPI pipeline setup failed: peer rank requested an invalid or different pipeline count",
                ));
            }
        } else if count == 0 {
            return Err(Fatal::new("at least one MPI pipeline is required"));
        } else if local_count < 0 {
            return Err(Fatal::new("MPI pipeline count exceeds i64::MAX"));
        }
        Ok(())
    }

    /// Collectively create `count` independent full-grid communicators before
    /// entering `Flow`.
    ///
    /// Unlike [`pipelines`](Self::pipelines), this skips row and column
    /// communicator duplicates when an algorithm only communicates on the full
    /// grid. Failures are coordinated across all ranks of the grid so that if
    /// any rank fails validation or error-handler setup, every rank returns
    /// `Err` without entering subsequent collectives alone.
    ///
    /// # Errors
    /// Returns an error for a zero or mismatched count, an MPI error-handler
    /// setup failure, or a setup failure on a peer rank.
    pub fn prepare_full_pipelines(&self, count: usize) -> Result<Vec<Communicator<'mpi>>, Fatal> {
        self.coordinate_pipeline_count(count)?;
        let mut first_error: Option<Fatal> = None;
        let comms = Self::duplicate_with_errors_return(&self.world, count, &mut first_error);
        self.coordinate_result(match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        })?;
        Ok(comms
            .into_iter()
            .map(|comm| Communicator {
                comm,
                tag_ub: self.tag_ub,
                _universe: self.universe,
                _local: PhantomData,
            })
            .collect())
    }

    /// Collectively create `count` independent chains for each grid direction.
    /// Call during outer submission, before submitting work on any chain.
    ///
    /// Failures are coordinated across all ranks of the grid so that if any
    /// rank fails validation or error-handler setup, every rank returns `Err`
    /// without entering subsequent collectives alone.
    ///
    /// # Errors
    /// Returns an error for a zero or mismatched count, an MPI error-handler
    /// setup failure, or a setup failure on a peer rank.
    pub fn pipelines<'env>(
        &self,
        flow: &mut Flow<'_, 'env>,
        count: usize,
    ) -> Result<Pipelines<'mpi>, Fatal>
    where
        'mpi: 'env,
    {
        self.coordinate_pipeline_count(count)?;

        let mut first_error: Option<Fatal> = None;
        let row_comms = Self::duplicate_with_errors_return(&self.row, count, &mut first_error);
        let col_comms = Self::duplicate_with_errors_return(&self.col, count, &mut first_error);
        let full_comms = Self::duplicate_with_errors_return(&self.world, count, &mut first_error);

        self.coordinate_result(match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        })?;

        let mut wrap = |comms: Vec<SimpleCommunicator>| -> Vec<Chain<Communicator<'mpi>>> {
            comms
                .into_iter()
                .map(|comm| {
                    flow.chain(Communicator {
                        comm,
                        tag_ub: self.tag_ub,
                        _universe: self.universe,
                        _local: PhantomData,
                    })
                })
                .collect()
        };
        Ok(Pipelines {
            row: wrap(row_comms),
            col: wrap(col_comms),
            full: wrap(full_comms),
        })
    }
}

/// Coordinator-local communicator stored in a Flow chain.
pub struct Communicator<'mpi> {
    comm: SimpleCommunicator,
    tag_ub: i32,
    _universe: &'mpi Universe,
    _local: PhantomData<Rc<()>>,
}

/// Scalar with a predefined MPI representation.
pub trait Scalar: Copy + Equivalence<Out = SystemDatatype> {}
impl<T: Copy + Equivalence<Out = SystemDatatype>> Scalar for T {}

/// An owned MPI operation. Dropping an unfinished operation aborts the MPI
/// world without freeing its buffers: an active collective cannot be cancelled,
/// and waiting in `Drop` can deadlock. Complete it through Flow or by polling.
#[must_use]
pub struct Request<'mpi, T> {
    raw: ffi::MPI_Request,
    buffers: *mut (Vec<T>, Vec<T>),
    complete: bool,
    _local: PhantomData<(&'mpi Universe, Rc<()>)>,
}

impl<T> Pending for Request<'_, T> {
    fn poll(&mut self) -> Result<bool, Fatal> {
        if !self.complete {
            let mut flag = 0;
            // SAFETY: coordinator-only request, with both allocations still live.
            check(
                unsafe { ffi::MPI_Test(&mut self.raw, &mut flag, ffi::RSMPI_STATUS_IGNORE_fn()) },
                "MPI_Test",
            )?;
            self.complete = flag != 0;
        }
        Ok(self.complete)
    }
}

impl<T> Request<'_, T> {
    /// Return the completed buffer (receive buffer for reductions).
    ///
    /// # Panics
    /// Panics if the request has not completed.
    pub fn into_buffer(mut self) -> Vec<T> {
        assert!(self.complete, "MPI request has not completed");
        // SAFETY: only successful completion permits reconstructing the box.
        let (first, second) = *unsafe { Box::from_raw(self.buffers) };
        self.buffers = ptr::null_mut();
        if second.capacity() == 0 {
            first
        } else {
            second
        }
    }
}

impl<T> Drop for Request<'_, T> {
    fn drop(&mut self) {
        if !self.complete {
            on_fatal("unfinished MPI request dropped");
        }
        if !self.buffers.is_null() {
            // SAFETY: MPI no longer accesses either allocation, and the box
            // has not been consumed by into_buffer.
            drop(unsafe { Box::from_raw(self.buffers) });
        }
    }
}

impl<'mpi> Communicator<'mpi> {
    fn start<T: Scalar>(
        &self,
        mut first: Vec<T>,
        mut second: Vec<T>,
        call: &str,
        initiate: impl FnOnce(
            *mut c_void,
            *mut c_void,
            i32,
            ffi::MPI_Datatype,
            *mut ffi::MPI_Request,
        ) -> i32,
    ) -> Result<Request<'mpi, T>, Fatal> {
        let count = i32::try_from(first.len())
            .map_err(|_| Fatal::new("MPI buffer exceeds INT_MAX elements"))?;
        let datatype = T::equivalent_datatype().as_raw();
        let a = first.as_mut_ptr().cast();
        let b = second.as_mut_ptr().cast();
        // Transfer ownership before calling MPI. Even an initiation error must
        // not deallocate memory potentially handed to the MPI implementation.
        let buffers = Box::into_raw(Box::new((first, second)));
        let mut raw = ffi::RSMPI_REQUEST_NULL_fn();
        check(initiate(a, b, count, datatype, &mut raw), call)?;
        Ok(Request {
            raw,
            buffers,
            complete: false,
            _local: PhantomData,
        })
    }

    fn peer(&self, rank: i32) -> Result<(), Fatal> {
        if (0..self.comm.size()).contains(&rank) {
            Ok(())
        } else {
            Err(Fatal::new("MPI peer or root is outside its communicator"))
        }
    }

    fn tag(&self, tag: i32) -> Result<(), Fatal> {
        if (0..=self.tag_ub).contains(&tag) {
            Ok(())
        } else {
            Err(Fatal::new(format!(
                "MPI tag {tag} is outside 0..={}",
                self.tag_ub
            )))
        }
    }

    /// Largest permitted point-to-point tag.
    pub fn tag_upper_bound(&self) -> i32 {
        self.tag_ub
    }

    /// Start a broadcast in communicator order; root supplies the payload.
    ///
    /// # Errors
    /// Returns an error for invalid arguments or MPI initiation failure.
    pub fn broadcast<T: Scalar>(
        &self,
        root: i32,
        buffer: Vec<T>,
    ) -> Result<Request<'mpi, T>, Fatal> {
        self.peer(root)?;
        // SAFETY: start retains the writable buffer and passes its exact size.
        self.start(buffer, Vec::new(), "MPI_Ibcast", |a, _, n, t, req| unsafe {
            ffi::MPI_Ibcast(a, n, t, root, self.comm.as_raw(), req)
        })
    }

    /// Start a reduction. The result is defined only on root.
    ///
    /// # Errors
    /// Returns an error for invalid arguments or MPI initiation failure.
    pub fn reduce<T: Scalar>(
        &self,
        root: i32,
        op: SystemOperation,
        buffer: Vec<T>,
    ) -> Result<Request<'mpi, T>, Fatal> {
        self.peer(root)?;
        let output = buffer.clone();
        // SAFETY: separate equally sized input/output allocations stay live.
        self.start(buffer, output, "MPI_Ireduce", |a, b, n, t, req| unsafe {
            ffi::MPI_Ireduce(a, b, n, t, op.as_raw(), root, self.comm.as_raw(), req)
        })
    }

    /// Start an all-reduction in communicator order.
    ///
    /// # Errors
    /// Returns an error for invalid arguments or MPI initiation failure.
    pub fn all_reduce<T: Scalar>(
        &self,
        op: SystemOperation,
        buffer: Vec<T>,
    ) -> Result<Request<'mpi, T>, Fatal> {
        let output = buffer.clone();
        // SAFETY: separate equally sized input/output allocations stay live.
        self.start(buffer, output, "MPI_Iallreduce", |a, b, n, t, req| unsafe {
            ffi::MPI_Iallreduce(a, b, n, t, op.as_raw(), self.comm.as_raw(), req)
        })
    }

    /// Start a send. Concurrent messages between the same peers must use distinct tags.
    ///
    /// # Errors
    /// Returns an error for invalid arguments or MPI initiation failure.
    pub fn send<T: Scalar>(
        &self,
        peer: i32,
        tag: i32,
        buffer: Vec<T>,
    ) -> Result<Request<'mpi, T>, Fatal> {
        self.peer(peer)?;
        self.tag(tag)?;
        // SAFETY: the input allocation stays live until successful completion.
        self.start(buffer, Vec::new(), "MPI_Isend", |a, _, n, t, req| unsafe {
            ffi::MPI_Isend(a, n, t, peer, tag, self.comm.as_raw(), req)
        })
    }

    /// Start a receive into an initialized buffer sized for the incoming message.
    ///
    /// # Errors
    /// Returns an error for invalid arguments or MPI initiation failure.
    pub fn receive<T: Scalar>(
        &self,
        peer: i32,
        tag: i32,
        buffer: Vec<T>,
    ) -> Result<Request<'mpi, T>, Fatal> {
        self.peer(peer)?;
        self.tag(tag)?;
        // SAFETY: start retains the writable buffer and passes its exact size.
        self.start(buffer, Vec::new(), "MPI_Irecv", |a, _, n, t, req| unsafe {
            ffi::MPI_Irecv(a, n, t, peer, tag, self.comm.as_raw(), req)
        })
    }
}
