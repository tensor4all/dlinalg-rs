// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/factorization/cholesky/impl.h (distributed lower
// triangle, `call_L`) in DLA-Future at 09fe442.

use std::sync::{
    RwLock,
    atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};

use colmat::{
    Accum, MatMut, Par,
    dyn_stack::{MemBuffer, MemStack},
    linalg::{
        cholesky::llt::factor::{
            LltError, LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
        },
        matmul::{
            matmul,
            triangular::{self, BlockStructure},
        },
        triangular_solve::solve_lower_triangular_in_place,
    },
    traits::ComplexField,
};
use dlinalg_flow::{Data, Flow, Options, Priority, Stats, Use, run};
use mpi::collective::SystemOperation;
use threadteam::Exec;

use crate::{
    MatrixMut, PanelAxis, Tile, broadcast_panel_transposed,
    mpi::{Grid, Pipelines, Scalar},
};

/// Scalars supported by [`cholesky`]: `f32`, `f64`, `c32` and `c64`.
pub trait CholeskyScalar: Scalar + ComplexField + Send + Sync {
    /// The value `-1`.
    const MINUS_ONE: Self;
}

impl CholeskyScalar for f32 {
    const MINUS_ONE: Self = -1.0;
}
impl CholeskyScalar for f64 {
    const MINUS_ONE: Self = -1.0;
}
impl CholeskyScalar for colmat::c32 {
    const MINUS_ONE: Self = colmat::c32::new(-1.0, 0.0);
}
impl CholeskyScalar for colmat::c64 {
    const MINUS_ONE: Self = colmat::c64::new(-1.0, 0.0);
}

/// Outcome of [`cholesky`].
#[derive(Clone, Copy, Debug)]
pub struct CholeskyReport {
    /// Zero on success. Otherwise the order of the first leading minor that is
    /// not positive definite (as in LAPACK `potrf`), the same on all ranks.
    pub info: usize,
    /// Number of steps of which a diagonal or panel task on this rank started
    /// while trailing updates of the previous step were still unfinished here
    /// (lookahead). Zero in serial mode.
    pub overlapped_steps: usize,
    /// Number of steps of which a diagonal or panel kernel on this rank ran
    /// concurrently with an in-flight trailing update kernel of the previous
    /// step. Zero in serial mode and with a single compute thread.
    pub concurrent_steps: usize,
    /// Local execution counts.
    pub stats: Stats,
}

/// What the tasks record besides the matrix.
struct Trace {
    /// Unfinished trailing updates of each step on this rank (incremented at
    /// submission, decremented on completion).
    updates: Vec<AtomicUsize>,
    /// Trailing update kernels of each step currently executing on this rank.
    in_flight_updates: Vec<AtomicUsize>,
    /// Diagonal or panel kernels of each step currently executing on this rank.
    in_flight_panels: Vec<AtomicUsize>,
    /// Whether a panel task of the step started while updates of the previous
    /// step were still unfinished (lookahead).
    overlapped: Vec<AtomicBool>,
    /// Whether a panel kernel of the step ran concurrently with an in-flight
    /// update kernel of the previous step.
    concurrent: Vec<AtomicBool>,
}

/// Decrements an in-flight kernel counter when the kernel returns or unwinds.
struct InFlight<'a>(&'a AtomicUsize);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

impl Trace {
    fn new(steps: usize) -> Self {
        let zeros = || (0..steps).map(|_| AtomicUsize::new(0)).collect();
        let flags = || (0..steps).map(|_| AtomicBool::new(false)).collect();
        Self {
            updates: zeros(),
            in_flight_updates: zeros(),
            in_flight_panels: zeros(),
            overlapped: flags(),
            concurrent: flags(),
        }
    }

    fn enter_panel(&self, step: usize) -> InFlight<'_> {
        if step > 0 && self.updates[step - 1].load(SeqCst) > 0 {
            self.overlapped[step].store(true, SeqCst);
        }
        self.in_flight_panels[step].fetch_add(1, SeqCst);
        let guard = InFlight(&self.in_flight_panels[step]);
        if step > 0 && self.in_flight_updates[step - 1].load(SeqCst) > 0 {
            self.concurrent[step].store(true, SeqCst);
        }
        guard
    }

    fn enter_update(&self, step: usize) -> InFlight<'_> {
        self.in_flight_updates[step].fetch_add(1, SeqCst);
        let guard = InFlight(&self.in_flight_updates[step]);
        if step + 1 < self.in_flight_panels.len()
            && self.in_flight_panels[step + 1].load(SeqCst) > 0
        {
            self.concurrent[step + 1].store(true, SeqCst);
        }
        guard
    }
}

/// A column-major buffer backing one workspace tile.
struct Buffer<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: CholeskyScalar> Buffer<T> {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            // Any value: a tile is received before it is read.
            data: vec![T::MINUS_ONE; rows * cols],
        }
    }

    fn register<'env>(&'env mut self, f: &mut Flow<'_, 'env>) -> Data<Tile<'env, T>> {
        let tile = MatMut::from_column_major_slice_mut(&mut self.data, self.rows, self.cols);
        f.register(RwLock::new(tile))
    }
}

/// Receive tiles of one step: the column panel along the local rows and its
/// copy along the local columns.
struct Workspace<T> {
    panel: Vec<T>,
    mirror: Vec<T>,
}

/// Factor the Hermitian positive definite `matrix = L L^H` in place,
/// overwriting the lower triangle with `L`. The strict upper triangle is
/// neither read nor written.
///
/// Collective over the grid: every rank passes its part of the same matrix.
/// Tasks run on `exec` through `dlinalg-flow`; the calling thread performs the
/// MPI calls. If [`CholeskyReport::info`] is nonzero, the lower triangle holds
/// unspecified values.
///
/// MPI errors end the job, as configured by [`Grid::flow_options`], which is
/// applied to `options`.
///
/// # Panics
/// Panics if the matrix is not square, its row and column tiles differ in size
/// or do not meet on the diagonal, it is not distributed over `grid`, or its
/// order exceeds `i32::MAX`.
pub fn cholesky<T: CholeskyScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix: &mut MatrixMut<'_, T>,
) -> CholeskyReport {
    let dist = matrix.distribution();
    let (rows, cols) = (dist.rows, dist.cols);
    let (nb, row_ranks, r, row_offset) = rows.layout();
    let (col_nb, col_ranks, c, col_offset) = cols.layout();
    let n = rows.len();
    assert_eq!(n, cols.len(), "Cholesky requires a square matrix");
    assert!(i32::try_from(n).is_ok(), "matrix order exceeds i32::MAX");
    assert_eq!(nb, col_nb, "Cholesky requires square tiles");
    assert_eq!(row_offset, col_offset, "tiles must meet on the diagonal");
    let (nr, nc) = grid.shape();
    let (gr, gc) = grid.coords();
    assert!(
        (row_ranks, col_ranks, r, c) == (nr as usize, nc as usize, gr as usize, gc as usize),
        "matrix is not distributed over this grid"
    );

    let nt = rows.tiles();
    let width = |k: usize| rows.tile_range(k).expect("tile in range").len();
    // All steps with a trailing matrix have width `nb`, except a partial first
    // tile, which gets its own workspace.
    let first = if nt > 1 { width(0) } else { nb };
    let slot = move |k: usize| if k == 0 && first < nb { 2 } else { k % 2 };
    let row_heights: Vec<_> = (0..rows.local_tiles())
        .map(|i| width(rows.global_tile(i).expect("local row tile")))
        .collect();
    let col_heights: Vec<_> = (0..cols.local_tiles())
        .map(|j| width(cols.global_tile(j).expect("local column tile")))
        .collect();
    let slots = if nt <= 1 {
        0
    } else if first < nb {
        3
    } else {
        2
    };
    let mut workspaces: Vec<Workspace<Buffer<T>>> = (0..slots)
        .map(|s| {
            let w = if s == 2 { first } else { nb };
            Workspace {
                panel: row_heights.iter().map(|&h| Buffer::new(h, w)).collect(),
                mirror: col_heights.iter().map(|&h| Buffer::new(h, w)).collect(),
            }
        })
        .collect();
    // The diagonal tile received by the other ranks of its process column.
    let mut diagonals: Vec<Option<Buffer<T>>> = (0..nt)
        .map(|k| {
            let receives =
                k + 1 < nt && cols.tile_owner(k) == Some(c) && rows.tile_owner(k) != Some(r);
            receives.then(|| Buffer::new(width(k), width(k)))
        })
        .collect();

    let trace = Trace::new(nt);
    let result = AtomicUsize::new(0);
    let options = grid.flow_options(options);
    let local_rows = rows.local_tiles();
    let stats = {
        let (trace, result) = (&trace, &result);
        let (workspaces, diagonals) = (&mut workspaces, &mut diagonals);
        // A reborrowing view, because `into_tiles` consumes it.
        let tiles = matrix.submatrix_mut(0..n, 0..n).into_tiles();
        run(exec, options, move |f| {
            let pipelines = match grid.pipelines(f, 1) {
                Ok(pipelines) => pipelines,
                Err(error) => panic!("{error}"),
            };
            let a: Vec<_> = tiles.into_iter().map(|t| f.register(t)).collect();
            let workspaces: Vec<Workspace<Data<Tile<'_, T>>>> = workspaces
                .iter_mut()
                .map(|w| Workspace {
                    panel: w.panel.iter_mut().map(|b| b.register(f)).collect(),
                    mirror: w.mirror.iter_mut().map(|b| b.register(f)).collect(),
                })
                .collect();
            let diagonals: Vec<_> = diagonals
                .iter_mut()
                .map(|b| b.as_mut().map(|b| b.register(f)))
                .collect();
            let info = f.register(NO_FAILED_PIVOT);

            for k in 0..nt {
                let kr = rows.tile_owner(k).expect("tile owner");
                let kc = cols.tile_owner(k).expect("tile owner");
                if (kr, kc) == (r, c) {
                    let i = rows.local_tile_prefix(k);
                    let tile = &a[i + cols.local_tile_prefix(k) * local_rows];
                    let start = rows.tile_range(k).expect("tile in range").start;
                    potrf(f, trace, k, start, tile, &info);
                }
                if k + 1 == nt {
                    break;
                }
                let workspace = &workspaces[slot(k)];
                let row_start = rows.local_tile_prefix(k + 1);
                let col_start = cols.local_tile_prefix(k + 1);

                // Panel: broadcast only the lower triangle of the diagonal tile
                // down its column, then solve. Unlike DLA-Future's `call_L`,
                // which skips broadcasts on singleton communicator axes, this
                // helper (and `broadcast_panel_transposed` in `update`) still
                // issues broadcasts when a grid dimension is 1.
                if kc == c {
                    let lk = cols.local_tile_prefix(k);
                    let diagonal = if kr == r {
                        &a[rows.local_tile_prefix(k) + lk * local_rows]
                    } else {
                        diagonals[k].as_ref().expect("diagonal workspace")
                    };
                    broadcast_lower_diagonal(
                        f,
                        &pipelines,
                        kr as i32,
                        r as i32,
                        width(k),
                        diagonal,
                    );
                    for i in row_start..local_rows {
                        trsm(f, trace, k, diagonal, &a[i + lk * local_rows]);
                    }
                }

                // The owning column sends its matrix tiles without a copy.
                let panel: Vec<_> = (row_start..local_rows)
                    .map(|i| {
                        if kc == c {
                            a[i + cols.local_tile_prefix(k) * local_rows].clone()
                        } else {
                            workspace.panel[i].clone()
                        }
                    })
                    .collect();
                let mirrored: Vec<_> = (col_start..cols.local_tiles())
                    .map(|j| {
                        let global = cols.global_tile(j).expect("local column tile");
                        rows.local_tile(global)
                            .is_none()
                            .then(|| workspace.mirror[j].clone())
                    })
                    .collect();
                update(f, &pipelines, trace, k, dist, &a, &panel, &mirrored, kc);
            }

            f.comm(
                &pipelines.full[0],
                Use::Exclusive,
                &[info.write()],
                {
                    let info = info.clone();
                    move |comm, ctx| comm.all_reduce(SystemOperation::min(), vec![*ctx.read(&info)])
                },
                {
                    let info = info.clone();
                    move |request, ctx| *ctx.write(&info) = request.into_buffer()[0]
                },
            );
            result.store(pivot_info(*f.wait(&info)), SeqCst);
        })
    };
    CholeskyReport {
        info: result.load(SeqCst),
        overlapped_steps: trace.overlapped.iter().filter(|o| o.load(SeqCst)).count(),
        concurrent_steps: trace.concurrent.iter().filter(|c| c.load(SeqCst)).count(),
        stats,
    }
}

// Keep the reduction identity outside the range of valid 1-based pivots.
const NO_FAILED_PIVOT: i64 = i64::MAX;

fn record_pivot(status: &mut i64, start: usize, index: usize) {
    *status = (*status).min((start + index + 1) as i64);
}

fn pivot_info(reduced: i64) -> usize {
    if reduced == NO_FAILED_PIVOT {
        0
    } else {
        reduced as usize
    }
}

/// Broadcast only the lower triangle of a square diagonal tile along the column
/// communicator, so the owning rank never reads the strict upper triangle.
fn broadcast_lower_diagonal<'env, T: CholeskyScalar>(
    f: &mut Flow<'_, 'env>,
    pipelines: &Pipelines<'env>,
    root: i32,
    rank: i32,
    width: usize,
    tile: &Data<Tile<'env, T>>,
) {
    let is_root = rank == root;
    let access = if is_root { tile.read() } else { tile.write() };
    let count = width * (width + 1) / 2;
    let source = tile.clone();
    let dest = tile.clone();
    f.comm(
        &pipelines.col[0],
        Use::Exclusive,
        &[access],
        move |comm, ctx| {
            let packed = if is_root {
                let tile = ctx.read(&source);
                let tile = tile.try_read().expect("unlocked diagonal tile");
                debug_assert_eq!(tile.nrows(), width);
                debug_assert_eq!(tile.ncols(), width);
                let mut packed = Vec::with_capacity(count);
                for j in 0..width {
                    for i in j..width {
                        packed.push(tile[(i, j)]);
                    }
                }
                packed
            } else {
                vec![T::MINUS_ONE; count]
            };
            comm.broadcast(root, packed)
        },
        move |request, ctx| {
            if !is_root {
                let packed = request.into_buffer();
                assert_eq!(packed.len(), count);
                let tile = ctx.write(&dest);
                let mut tile = tile.try_write().expect("unlocked diagonal tile");
                debug_assert_eq!(tile.nrows(), width);
                debug_assert_eq!(tile.ncols(), width);
                let mut index = 0;
                for j in 0..width {
                    for i in j..width {
                        tile[(i, j)] = packed[index];
                        index += 1;
                    }
                }
            }
        },
    );
}

/// Broadcast the column panel of step `k` and update the trailing matrix.
#[allow(clippy::too_many_arguments)]
fn update<'env, T: CholeskyScalar>(
    f: &mut Flow<'_, 'env>,
    pipelines: &Pipelines<'env>,
    trace: &'env Trace,
    k: usize,
    dist: crate::Distribution,
    a: &[Data<Tile<'env, T>>],
    panel: &[Data<Tile<'env, T>>],
    mirrored: &[Option<Data<Tile<'env, T>>>],
    root: usize,
) {
    let (rows, cols) = (dist.rows, dist.cols);
    let (r, c) = (rows.layout().2, cols.layout().2);
    let nt = rows.tiles();
    let n = rows.len();
    let tail = rows.tile_range(k + 1).expect("trailing tile").start..n;
    broadcast_panel_transposed(
        f,
        pipelines,
        0,
        PanelAxis::Column,
        root as i32,
        c as i32,
        rows.subaxis(tail.clone()),
        cols.subaxis(tail),
        panel,
        mirrored,
    );

    let local_rows = rows.local_tiles();
    let row_start = rows.local_tile_prefix(k + 1);
    let col_start = cols.local_tile_prefix(k + 1);
    for j in col_start..cols.local_tiles() {
        let global = cols.global_tile(j).expect("local column tile");
        // Look-ahead: the next panel is updated first.
        let priority = if global == k + 1 {
            Priority::High
        } else {
            Priority::Normal
        };
        let right = match &mirrored[j - col_start] {
            Some(tile) => tile,
            None => &panel[rows.local_tile_prefix(global) - row_start],
        };
        if rows.tile_owner(global) == Some(r) {
            let i = rows.local_tile_prefix(global);
            herk(f, trace, k, priority, right, &a[i + j * local_rows]);
        }
        for g in global + 1..nt {
            if let Some(i) = rows.local_tile(g) {
                let left = &panel[i - row_start];
                gemm(f, trace, k, priority, left, right, &a[i + j * local_rows]);
            }
        }
    }
}

fn potrf<'env, T: CholeskyScalar>(
    f: &mut Flow<'_, 'env>,
    trace: &'env Trace,
    k: usize,
    start: usize,
    tile: &Data<Tile<'env, T>>,
    info: &Data<i64>,
) {
    let (output, status) = (tile.clone(), info.clone());
    f.task(Priority::High, &[tile.write(), info.write()], move |ctx| {
        let tile = ctx.write(&output);
        let mut tile = tile.try_write().expect("unlocked tile");
        let order = tile.nrows();
        let mut memory = MemBuffer::new(cholesky_in_place_scratch::<T>(
            order,
            Par::Seq.shape(),
            Default::default(),
        ));
        let active = trace.enter_panel(k);
        let factored = cholesky_in_place(
            tile.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut memory),
            Default::default(),
        );
        drop(active);
        if let Err(LltError::NonPositivePivot { index }) = factored {
            // The order fits, as checked on entry.
            let mut status = ctx.write(&status);
            record_pivot(&mut status, start, index);
        }
    });
}

fn trsm<'env, T: CholeskyScalar>(
    f: &mut Flow<'_, 'env>,
    trace: &'env Trace,
    k: usize,
    diagonal: &Data<Tile<'env, T>>,
    tile: &Data<Tile<'env, T>>,
) {
    let (input, output) = (diagonal.clone(), tile.clone());
    f.task(
        Priority::High,
        &[diagonal.read(), tile.write()],
        move |ctx| {
            let diagonal = ctx.read(&input);
            let diagonal = diagonal.try_read().expect("unlocked tile");
            let tile = ctx.write(&output);
            let mut tile = tile.try_write().expect("unlocked tile");
            let active = trace.enter_panel(k);
            // X L^H = B, solved as conj(L) X^T = B^T.
            solve_lower_triangular_in_place(
                diagonal.as_ref().conjugate(),
                tile.as_mut().transpose_mut(),
                Par::Seq,
            );
            drop(active);
        },
    );
}

fn herk<'env, T: CholeskyScalar>(
    f: &mut Flow<'_, 'env>,
    trace: &'env Trace,
    k: usize,
    priority: Priority,
    panel: &Data<Tile<'env, T>>,
    tile: &Data<Tile<'env, T>>,
) {
    let (input, output) = (panel.clone(), tile.clone());
    trace.updates[k].fetch_add(1, SeqCst);
    f.task(priority, &[panel.read(), tile.write()], move |ctx| {
        let panel = ctx.read(&input);
        let panel = panel.try_read().expect("unlocked tile");
        let tile = ctx.write(&output);
        let mut tile = tile.try_write().expect("unlocked tile");
        let active = trace.enter_update(k);
        triangular::matmul(
            tile.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Add,
            panel.as_ref(),
            BlockStructure::Rectangular,
            panel.as_ref().adjoint(),
            BlockStructure::Rectangular,
            T::MINUS_ONE,
            Par::Seq,
        );
        drop(active);
        trace.updates[k].fetch_sub(1, SeqCst);
    });
}

fn gemm<'env, T: CholeskyScalar>(
    f: &mut Flow<'_, 'env>,
    trace: &'env Trace,
    k: usize,
    priority: Priority,
    left: &Data<Tile<'env, T>>,
    right: &Data<Tile<'env, T>>,
    tile: &Data<Tile<'env, T>>,
) {
    let (lhs, rhs, output) = (left.clone(), right.clone(), tile.clone());
    trace.updates[k].fetch_add(1, SeqCst);
    f.task(
        priority,
        &[left.read(), right.read(), tile.write()],
        move |ctx| {
            let left = ctx.read(&lhs);
            let left = left.try_read().expect("unlocked tile");
            let right = ctx.read(&rhs);
            let right = right.try_read().expect("unlocked tile");
            let tile = ctx.write(&output);
            let mut tile = tile.try_write().expect("unlocked tile");
            let active = trace.enter_update(k);
            matmul(
                tile.as_mut(),
                Accum::Add,
                left.as_ref(),
                right.as_ref().adjoint(),
                T::MINUS_ONE,
                Par::Seq,
            );
            drop(active);
            trace.updates[k].fetch_sub(1, SeqCst);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::{NO_FAILED_PIVOT, pivot_info, record_pivot};

    #[test]
    fn reports_last_pivot_at_maximum_order() {
        let mut status = NO_FAILED_PIVOT;
        record_pivot(&mut status, i32::MAX as usize - 1, 0);
        assert_eq!(pivot_info(status), i32::MAX as usize);
        assert_eq!(pivot_info(NO_FAILED_PIVOT), 0);
    }
}
