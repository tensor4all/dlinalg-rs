// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Grid adapted from DLA-Future include/dlaf/communication/communicator_grid.h at 09fe442.
//! Coordinator-only MPI communicators and owned nonblocking requests.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    ffi::c_void,
    marker::PhantomData,
    ptr,
    rc::Rc,
};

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

fn comm_dup(base: ffi::MPI_Comm, out: &mut ffi::MPI_Comm) -> i32 {
    // SAFETY: called with a live communicator, collectively by its members.
    unsafe { ffi::MPI_Comm_dup(base, out) }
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

/// Which communicator of the grid a duplicate was made from.
#[derive(Clone, Copy)]
enum Direction {
    Row,
    Col,
    Full,
}

/// Duplicates kept for reuse, because `MPI_Comm_dup` synchronizes its members
/// several times and would dominate small problems.
///
/// Duplicates are numbered per direction in the order of the collective calls
/// that made them, so a number means the same communicator on every rank. The
/// ranks may return them at different times; [`Grid::lease`] reuses only those
/// which every rank has returned.
#[derive(Default)]
struct Cache {
    made: [usize; 3],
    idle: [BTreeMap<usize, SimpleCommunicator>; 3],
}

impl Cache {
    /// Duplicates numbered from here on are freed instead of kept.
    const LIMIT: usize = u64::BITS as usize;

    /// Bit `i` is set if duplicate `i` is idle on this rank.
    fn mask(&self, direction: Direction) -> u64 {
        self.idle[direction as usize]
            .keys()
            .fold(0, |mask, &number| mask | 1 << number)
    }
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
    cache: Rc<RefCell<Cache>>,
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
            cache: Rc::default(),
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

    fn duplicate_with_errors_return<const N: usize>(
        &self,
        bases: [&SimpleCommunicator; N],
        counts: [usize; N],
        mut duplicate: impl FnMut(ffi::MPI_Comm, &mut ffi::MPI_Comm) -> i32,
    ) -> Result<[Vec<SimpleCommunicator>; N], Fatal> {
        let bases = bases.map(|comm| comm.as_raw());
        let mut saved = [None; N];
        let setup = bases.iter().zip(&mut saved).try_for_each(|(&base, slot)| {
            let mut handler = std::mem::MaybeUninit::uninit();
            // SAFETY: base is live, and MPI initializes handler on success.
            let status = unsafe { ffi::MPI_Comm_get_errhandler(base, handler.as_mut_ptr()) };
            check(status, "MPI_Comm_get_errhandler")?;
            // SAFETY: the successful get initialized handler and owns a reference.
            *slot = Some(unsafe { handler.assume_init() });
            // MPI_Comm_dup uses the input communicator's handler and inherits it.
            // SAFETY: the base and predefined handler are live.
            let status =
                unsafe { ffi::MPI_Comm_set_errhandler(base, ffi::RSMPI_ERRORS_RETURN_fn()) };
            check(status, "MPI_Comm_set_errhandler")
        });
        let result = self.coordinate_result(setup).and_then(|()| {
            let mut comms = std::array::from_fn(|_| Vec::new());
            for ((base, count), group) in bases.into_iter().zip(counts).zip(&mut comms) {
                for _ in 0..count {
                    // SAFETY: MPI is initialized; COMM_NULL is the output sentinel.
                    let mut raw = unsafe { ffi::RSMPI_COMM_NULL };
                    let status = duplicate(base, &mut raw);
                    // Never adopt (and collectively free) a partial duplicate if
                    // any peer may not have received a valid handle.
                    self.coordinate_result(check(status, "MPI_Comm_dup"))?;
                    // SAFETY: successful dup produces a new owned intracommunicator.
                    group.push(unsafe { SimpleCommunicator::from_raw(raw) });
                }
            }
            Ok(comms)
        });
        let mut restored = Ok(());
        for (base, handler) in bases.into_iter().zip(saved) {
            if let Some(mut handler) = handler {
                // SAFETY: both the base and its saved handler are live.
                let status = unsafe { ffi::MPI_Comm_set_errhandler(base, handler) };
                // SAFETY: the successful get owns one reference which must be freed.
                let freed = unsafe { ffi::MPI_Errhandler_free(&mut handler) };
                restored = restored
                    .and(check(status, "MPI_Comm_set_errhandler (restore)"))
                    .and(check(freed, "MPI_Errhandler_free"));
            }
        }
        let restored = self.coordinate_result(restored);
        let comms = result?;
        restored?;
        Ok(comms)
    }

    /// Collectively obtain `count` communicators per direction, idle duplicates
    /// first. A single agreement covers `local`, the count and which duplicates
    /// are idle everywhere; only making new ones takes further agreements.
    fn lease<T, const N: usize>(
        &self,
        local: Result<T, Fatal>,
        directions: [Direction; N],
        count: usize,
    ) -> Result<(T, [Vec<Communicator<'mpi>>; N]), Fatal> {
        let requested = count as u64;
        let mut agreed = [0_u64; 6];
        {
            let cache = self.cache.borrow();
            let mine = [
                if local.is_ok() { u64::MAX } else { 0 },
                // Equal on all ranks iff the two conjunctions are complements.
                requested,
                !requested,
                cache.mask(Direction::Row),
                cache.mask(Direction::Col),
                cache.mask(Direction::Full),
            ];
            if self.world.size() > 1 {
                self.world.all_reduce_into(
                    &mine[..],
                    &mut agreed[..],
                    SystemOperation::bitwise_and(),
                );
            } else {
                agreed = mine;
            }
        }
        let [all_ok, all_bits, all_complement, idle @ ..] = agreed;
        let value = local?;
        if all_ok == 0 {
            return Err(Fatal::new("collective setup failed on a peer rank"));
        }
        if count == 0 {
            return Err(Fatal::new("at least one MPI pipeline is required"));
        }
        if all_bits != !all_complement {
            return Err(Fatal::new(
                "MPI pipeline setup failed: a peer rank requested a different pipeline count",
            ));
        }

        let mut leased = directions.map(|direction| {
            let mut cache = self.cache.borrow_mut();
            (0..Cache::LIMIT)
                .filter(|number| idle[direction as usize] >> number & 1 == 1)
                .take(count)
                .map(|number| {
                    let comm = cache.idle[direction as usize]
                        .remove(&number)
                        .expect("idle on every rank");
                    self.communicator(comm, direction, number)
                })
                .collect::<Vec<_>>()
        });
        let missing = std::array::from_fn(|i| count - leased[i].len());
        if missing != [0; N] {
            let bases = directions.map(|direction| match direction {
                Direction::Row => &self.row,
                Direction::Col => &self.col,
                Direction::Full => &self.world,
            });
            let made = self.duplicate_with_errors_return(bases, missing, comm_dup)?;
            for ((direction, group), comms) in directions.into_iter().zip(&mut leased).zip(made) {
                for comm in comms {
                    let number = self.cache.borrow().made[direction as usize];
                    self.cache.borrow_mut().made[direction as usize] += 1;
                    group.push(self.communicator(comm, direction, number));
                }
            }
        }
        Ok((value, leased))
    }

    fn communicator(
        &self,
        comm: SimpleCommunicator,
        direction: Direction,
        number: usize,
    ) -> Communicator<'mpi> {
        Communicator {
            lease: Rc::new(Lease {
                comm: Some(comm),
                direction,
                number,
                discard: Cell::new(false),
                cache: self.cache.clone(),
            }),
            tag_ub: self.tag_ub,
            _universe: self.universe,
        }
    }

    pub(crate) fn prepare_full_pipelines_after<T>(
        &self,
        local: Result<T, Fatal>,
        count: usize,
    ) -> Result<(T, Vec<Communicator<'mpi>>), Fatal> {
        let (prepared, [full]) = self.lease(local, [Direction::Full], count)?;
        Ok((prepared, full))
    }

    /// Collectively create `count` independent full-grid communicators before
    /// entering `Flow`.
    ///
    /// Unlike [`pipelines`](Self::pipelines), this skips row and column
    /// communicator duplicates when an algorithm only communicates on the full
    /// grid. Failures are coordinated across all ranks of the grid so that if
    /// any rank fails validation, duplication, or error-handler setup, every
    /// rank returns `Err` without entering subsequent collectives alone.
    ///
    /// The grid keeps the communicators and hands them out again once they are
    /// dropped and every [`Request`] started on them has completed, so only the
    /// first calls pay for duplicating them. Every operation started on one must
    /// therefore be matched on the other ranks, as it is after a completed run;
    /// one dropped by a panic is not reused.
    ///
    /// # Errors
    /// Returns an error for a zero or mismatched count, an MPI duplication or
    /// error-handler failure, or a setup failure on a peer rank.
    pub fn prepare_full_pipelines(&self, count: usize) -> Result<Vec<Communicator<'mpi>>, Fatal> {
        Ok(self.prepare_full_pipelines_after(Ok(()), count)?.1)
    }

    /// Collectively create `count` independent chains for each grid direction.
    /// Call during outer submission, before submitting work on any chain.
    ///
    /// Failures are coordinated across all ranks of the grid so that if any
    /// rank fails validation, duplication, or error-handler setup, every rank
    /// returns `Err` without entering subsequent collectives alone.
    ///
    /// The grid keeps the communicators and hands them out again once they are
    /// dropped and every [`Request`] started on them has completed, so only the
    /// first calls pay for duplicating them. Every operation started on one must
    /// therefore be matched on the other ranks, as it is after a completed run;
    /// one dropped by a panic is not reused.
    ///
    /// # Errors
    /// Returns an error for a zero or mismatched count, an MPI duplication or
    /// error-handler failure, or a setup failure on a peer rank.
    pub fn pipelines<'env>(
        &self,
        flow: &mut Flow<'_, 'env>,
        count: usize,
    ) -> Result<Pipelines<'mpi>, Fatal>
    where
        'mpi: 'env,
    {
        let directions = [Direction::Row, Direction::Col, Direction::Full];
        let ((), leased) = self.lease(Ok(()), directions, count)?;
        let [row, col, full] =
            leased.map(|comms| comms.into_iter().map(|comm| flow.chain(comm)).collect());
        Ok(Pipelines { row, col, full })
    }
}

#[cfg(test)]
#[test]
fn pipeline_setup_failures_are_coordinated() {
    let (universe, _) = mpi::initialize_with_threading(Threading::Funneled).unwrap();
    let world = universe.world();
    let grid = Grid::new(&universe, 1, world.size()).unwrap();
    let root = world.rank() == 0;
    let peer_error = "collective setup failed on a peer rank";

    // Each column is a singleton, so it can inject failure independently.
    let base = grid.col.as_raw();
    // SAFETY: the grid owns a live communicator.
    let original = unsafe { test_errhandler(base) };
    let mut successful_duplicate = None;
    let mut calls = 0;
    let result = grid.duplicate_with_errors_return([&grid.col], [2], |base, out| {
        // SAFETY: called inside the duplicate step with a live communicator.
        assert_eq!(
            unsafe { test_errhandler(base) },
            ffi::RSMPI_ERRORS_RETURN_fn()
        );
        calls += 1;
        if root {
            ffi::MPI_ERR_OTHER as i32
        } else {
            let status = comm_dup(base, out);
            if status == ffi::MPI_SUCCESS as i32 {
                successful_duplicate = Some(*out);
            }
            status
        }
    });
    let error = result
        .err()
        .expect("every rank must see the duplication failure");
    assert!(
        error
            .to_string()
            .contains(if root { "MPI_Comm_dup" } else { peer_error })
    );
    assert_eq!(calls, 1, "no rank may enter the next duplicate");
    // SAFETY: the grid still owns the same live communicator.
    assert_eq!(unsafe { test_errhandler(base) }, original);
    if let Some(raw) = successful_duplicate {
        // SAFETY: this test knows the duplicate is a complete singleton.
        unsafe {
            assert_eq!(test_errhandler(raw), ffi::RSMPI_ERRORS_RETURN_fn());
            drop(SimpleCommunicator::from_raw(raw));
        }
    }

    let local = if root {
        Err(Fatal::new("injected local preparation failure"))
    } else {
        Ok(())
    };
    let error = grid
        .prepare_full_pipelines_after(local, 2)
        .err()
        .expect("every rank must see the preparation failure");
    assert!(error.to_string().contains(if root {
        "injected local preparation failure"
    } else {
        peer_error
    }));
    assert_eq!(grid.prepare_full_pipelines(2).unwrap().len(), 2);
    let pool = threadteam::Pool::builder().threads(1).build().unwrap();
    let mut exec = threadteam::Exec::new(&pool, 1).unwrap();
    dlinalg_flow::run(&mut exec, Options::default(), |flow| {
        assert!(grid.pipelines(flow, if root { 0 } else { 2 }).is_err());
    });
    check_reuse(&grid);
    check_retained_request(&grid);
}

/// Communicators are reused only when idle on every rank, and never after a
/// panic, even if the ranks disagree about it.
#[cfg(test)]
fn check_reuse(grid: &Grid<'_>) {
    let numbers =
        |comms: &[Communicator<'_>]| comms.iter().map(|c| c.lease.number).collect::<Vec<_>>();
    let root = grid.world.rank() == 0;
    let made = || grid.cache.borrow().made[Direction::Full as usize];
    // Every rank must hold the same communicators in the same order.
    let connected = |comms: &[Communicator<'_>]| {
        for (i, comm) in comms.iter().enumerate() {
            let mine = [i as u64, comm.lease.number as u64];
            let mut request = comm
                .all_reduce(SystemOperation::max(), mine.to_vec())
                .unwrap();
            while !request.poll().unwrap() {}
            assert_eq!(request.into_buffer(), mine);
        }
    };

    let mut first = grid.prepare_full_pipelines(2).unwrap();
    let (before, reused) = (made(), numbers(&first));
    connected(&first);
    // One rank keeps a communicator which the others have returned.
    let mut kept = first.pop();
    drop(first);
    if !root {
        kept = None;
    }
    let second = grid.prepare_full_pipelines(2).unwrap();
    assert_eq!(numbers(&second), [reused[0], before]);
    assert_eq!(made(), before + 1);
    connected(&second);
    drop((kept, second));
    let third = grid.prepare_full_pipelines(3).unwrap();
    assert_eq!(numbers(&third), [reused[0], reused[1], before]);
    assert_eq!(made(), before + 1, "nothing left to duplicate");
    connected(&third);

    // Only one rank panics, so only that rank discards the communicator.
    drop(third);
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    for budget in [1, 2] {
        let before = made();
        let lost = grid.prepare_full_pipelines(1).unwrap();
        let number = lost[0].lease.number;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut exec = threadteam::Exec::new(&pool, budget).unwrap();
            dlinalg_flow::run(&mut exec, Options::default(), |flow| {
                for comm in lost {
                    let _chain = flow.chain(comm);
                }
                assert!(!root, "injected panic");
            });
        }));
        assert_eq!(outcome.is_err(), root);
        let count = Cache::LIMIT.min(before);
        let next = grid.prepare_full_pipelines(count).unwrap();
        assert!(!numbers(&next).contains(&number), "reused after a panic");
        connected(&next);
    }
}

/// A request that outlives its communicator keeps it from being reused until
/// the operation completes, and forever if the communicator was dropped by a
/// panic.
#[cfg(test)]
fn check_retained_request(grid: &Grid<'_>) {
    const TAG: i32 = 7;
    const OLD: u64 = 1;
    const NEW: u64 = 2;
    fn wait(mut request: Request<'_, u64>) -> Vec<u64> {
        while !request.poll().unwrap() {}
        request.into_buffer()
    }
    let (rank, size) = (grid.world.rank(), grid.world.size());
    let sender = size - 1;
    let full = Direction::Full as usize;

    // Rank 0 keeps only the receive; every rank drops the communicator. The
    // sender needs a cached communicator of its own, hence at least two ranks.
    if size > 1 {
        let comm = grid.prepare_full_pipelines(1).unwrap().pop().unwrap();
        let number = comm.lease.number;
        let mut retained = (rank == 0).then(|| comm.receive(sender, TAG, vec![0_u64]).unwrap());
        drop(comm);
        assert_eq!(
            grid.cache.borrow().idle[full].contains_key(&number),
            rank != 0
        );

        // The same peers and tag on the next lease must not reach the receive.
        let next = grid.prepare_full_pipelines(1).unwrap().pop().unwrap();
        assert_ne!(next.lease.number, number, "reused with an active receive");
        if rank == sender {
            wait(next.send(0, TAG, vec![NEW]).unwrap());
        }
        if let Some(request) = &mut retained {
            assert_eq!(wait(next.receive(sender, TAG, vec![0]).unwrap()), [NEW]);
            assert!(!request.poll().unwrap(), "matched the next lease's message");
        }
        drop(next);

        // Match the receive on the old communicator, which becomes reusable.
        // Not before rank 0 has seen it pending.
        grid.world.barrier();
        if rank == sender {
            let cache = grid.cache.borrow();
            cache.idle[full][&number]
                .process_at_rank(0)
                .send_with_tag(&OLD, TAG);
        }
        if let Some(request) = retained {
            assert_eq!(wait(request), [OLD]);
        }
        let again = grid.prepare_full_pipelines(1).unwrap();
        assert_eq!(again[0].lease.number, number, "released on completion");
    }

    // The panic is over when the last request completes.
    let comm = grid.prepare_full_pipelines(1).unwrap().pop().unwrap();
    let number = comm.lease.number;
    let receive = comm.receive(rank, TAG, vec![0_u64]).unwrap();
    let send = comm.send(rank, TAG, vec![OLD]).unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _comm = comm;
        panic!("injected panic");
    }));
    assert!(outcome.is_err());
    wait(send);
    assert_eq!(wait(receive), [OLD]);
    assert!(!grid.cache.borrow().idle[full].contains_key(&number));
}

#[cfg(test)]
unsafe fn test_errhandler(comm: ffi::MPI_Comm) -> ffi::MPI_Errhandler {
    let mut handler = std::mem::MaybeUninit::uninit();
    // SAFETY: caller provides a live communicator; get grants a reference.
    unsafe {
        check(
            ffi::MPI_Comm_get_errhandler(comm, handler.as_mut_ptr()),
            "MPI_Comm_get_errhandler",
        )
        .unwrap();
        let handler = handler.assume_init();
        let mut reference = handler;
        check(
            ffi::MPI_Errhandler_free(&mut reference),
            "MPI_Errhandler_free",
        )
        .unwrap();
        handler
    }
}

/// A duplicate in use. It is shared by its [`Communicator`] and the unfinished
/// [`Request`]s started on it; the last of them returns it to the cache, so an
/// active operation can never match the traffic of the next user.
struct Lease {
    /// Present until dropped.
    comm: Option<SimpleCommunicator>,
    direction: Direction,
    number: usize,
    /// Free the duplicate instead of returning it.
    discard: Cell<bool>,
    cache: Rc<RefCell<Cache>>,
}

impl Lease {
    fn comm(&self) -> &SimpleCommunicator {
        self.comm.as_ref().expect("present until dropped")
    }
}

/// Coordinator-local communicator stored in a Flow chain.
///
/// Its [`Grid`] reuses it once it is dropped and all requests started on it
/// have completed; see [`Grid::pipelines`].
pub struct Communicator<'mpi> {
    lease: Rc<Lease>,
    tag_ub: i32,
    _universe: &'mpi Universe,
}

impl Drop for Communicator<'_> {
    fn drop(&mut self) {
        // A cancelled run can leave messages or collectives unmatched, which
        // the next user of the communicator would receive. Record it here: a
        // request may release the lease after the panic has been caught.
        if std::thread::panicking() {
            self.lease.discard.set(true);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.number < Cache::LIMIT
            && !self.discard.get()
            && let Some(comm) = self.comm.take()
        {
            self.cache.borrow_mut().idle[self.direction as usize].insert(self.number, comm);
        }
    }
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
    /// Keeps the communicator from being reused until the operation completes.
    lease: Option<Rc<Lease>>,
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
            if flag != 0 {
                self.complete = true;
                self.lease = None;
            }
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
    fn comm(&self) -> &SimpleCommunicator {
        self.lease.comm()
    }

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
        let started = check(initiate(a, b, count, datatype, &mut raw), call);
        if started.is_err() {
            // The peers' operations may stay unmatched.
            self.lease.discard.set(true);
        }
        started?;
        Ok(Request {
            raw,
            buffers,
            complete: false,
            lease: Some(self.lease.clone()),
            _local: PhantomData,
        })
    }

    fn peer(&self, rank: i32) -> Result<(), Fatal> {
        if (0..self.comm().size()).contains(&rank) {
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
            ffi::MPI_Ibcast(a, n, t, root, self.comm().as_raw(), req)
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
            ffi::MPI_Ireduce(a, b, n, t, op.as_raw(), root, self.comm().as_raw(), req)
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
            ffi::MPI_Iallreduce(a, b, n, t, op.as_raw(), self.comm().as_raw(), req)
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
            ffi::MPI_Isend(a, n, t, peer, tag, self.comm().as_raw(), req)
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
            ffi::MPI_Irecv(a, n, t, peer, tag, self.comm().as_raw(), req)
        })
    }
}
