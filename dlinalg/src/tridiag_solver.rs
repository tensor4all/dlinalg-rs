// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/tridiag_solver/{impl.h,kernels.h,
// merge.h} (distributed CPU path) in DLA-Future at 09fe442.
//! Eigenvalues and eigenvectors of a symmetric tridiagonal matrix by Cuppen's
//! divide and conquer.
//!
//! The matrix is cut at the tile boundaries. Each diagonal tile is solved by one
//! rank, and neighbouring solutions are merged along a binary tree. With
//! `e0 = diag(Q1, Q2)` and the update vector `z` from the rows at the cut, a merge
//!
//! 1. deflates: values of `d` which do not change are set aside, after rotating
//!    columns of `e0` where two values nearly agree;
//! 2. arranges the columns of `e0` in `e1`, on each rank by their nonzero rows;
//! 3. computes the eigenvectors `e2` of what remains, `diag(d) + rho z z^T`;
//! 4. forms `e0 = e1 e2`, leaving the columns unsorted.
//!
//! Only the last merge is followed by sorting the columns.
//!
//! # Tasks
//!
//! How many values are deflated is known only when step 1 has run, so steps 1
//! and 4 are expansions. The merges are submitted level by level, and those of
//! a level take turns with a few sets of communicators and buffers, so that
//! independent merges can overlap.

mod columns;
mod deflation;
mod multiply;
mod rank_one;

use std::{ops::Range, rc::Rc, sync::Arc};

use colmat::{
    MatMut, Par, ParShape,
    diag::{DiagMut, DiagRef},
    dyn_stack::{MemBuffer, MemStack},
    linalg::evd::{
        ComputeEigenvectors, tridiagonal_self_adjoint_evd, tridiagonal_self_adjoint_evd_scratch,
    },
    traits::RealField,
};
use dlinalg_flow::{Chain, Data, Flow, Options, Priority, Stats, Use, run};
use threadteam::Exec;

use crate::{
    Distribution, Matrix, MatrixMut, Real, TridiagScalar,
    mpi::{Communicator, Grid},
    tile_tasks::{Handle, assert_on_grid, assert_square, local_sizes},
};
use deflation::{Plan, System};
use rank_one::Part;

/// Sets of communicators and buffers, and so merges in flight.
const SLOTS: usize = 4;

/// Real scalars of [`tridiagonal_eigen`]: `f32` and `f64`.
pub trait SolverReal: Real + RealField {
    /// `1.0`.
    const ONE: Self;
    /// `0.5`.
    const HALF: Self;
    /// `2.0`.
    const TWO: Self;
    /// The square root of one half.
    const SQRT_HALF: Self;
    /// Eight times the distance from one to the next larger value.
    const EIGHT_EPSILON: Self;
    /// The inverse of the smallest normal value, a power of two.
    const LARGE: Self;
    /// Absolute value.
    fn magnitude(self) -> Self;
    /// Square root.
    fn root(self) -> Self;
    /// `sqrt(self^2 + other^2)` without undue overflow.
    fn hypotenuse(self, other: Self) -> Self;
    /// The magnitude of `self` with the sign of `other`.
    fn with_sign(self, other: Self) -> Self;
    /// The nearest value in `[low, high]`.
    fn clamped(self, low: Self, high: Self) -> Self;
    /// The largest power of two not above the magnitude of a normal number.
    /// Zero for zero and subnormal numbers.
    fn power_of_two(self) -> Self;
}

macro_rules! solver_real {
    ($t:ident, $large:literal, $half:expr) => {
        impl SolverReal for $t {
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;
            const TWO: Self = 2.0;
            const SQRT_HALF: Self = $half;
            const EIGHT_EPSILON: Self = 8.0 * $t::EPSILON;
            const LARGE: Self = $t::from_bits($large);
            fn magnitude(self) -> Self {
                self.abs()
            }
            fn root(self) -> Self {
                self.sqrt()
            }
            fn hypotenuse(self, other: Self) -> Self {
                self.hypot(other)
            }
            fn with_sign(self, other: Self) -> Self {
                self.copysign(other)
            }
            fn clamped(self, low: Self, high: Self) -> Self {
                self.clamp(low, high)
            }
            fn power_of_two(self) -> Self {
                // Only the exponent, which is all ones for infinity.
                $t::from_bits(self.to_bits() & $t::INFINITY.to_bits())
            }
        }
    };
}
// 2^126 and 2^1022.
solver_real!(f32, 0x7e80_0000, std::f32::consts::FRAC_1_SQRT_2);
solver_real!(f64, 0x7fd0_0000_0000_0000, std::f64::consts::FRAC_1_SQRT_2);

/// Scalars of the eigenvector matrix of [`tridiagonal_eigen`]: `f32`, `f64`,
/// `c32` and `c64`.
pub trait EigenvectorScalar: TridiagScalar<Float: SolverReal> {
    /// Convert from the real type.
    fn from_float(value: Self::Float) -> Self;
    /// The same view if the scalar is real, otherwise `None`.
    fn as_float(view: MatMut<'_, Self>) -> Option<MatMut<'_, Self::Float>>;
}

macro_rules! eigenvector_scalar {
    ($t:ty, $from:expr, $view:expr) => {
        impl EigenvectorScalar for $t {
            fn from_float(value: Self::Float) -> Self {
                $from(value)
            }
            fn as_float(view: MatMut<'_, Self>) -> Option<MatMut<'_, Self::Float>> {
                $view(view)
            }
        }
    };
}
eigenvector_scalar!(f32, |x| x, Some);
eigenvector_scalar!(f64, |x| x, Some);
eigenvector_scalar!(colmat::c32, |x| colmat::c32::new(x, 0.0), |_| None);
eigenvector_scalar!(colmat::c64, |x| colmat::c64::new(x, 0.0), |_| None);

/// Outcome of [`tridiagonal_eigen`].
#[derive(Clone, Debug)]
pub struct TridiagonalEigen<R> {
    /// The eigenvalues in ascending order, on every rank.
    pub eigenvalues: Vec<R>,
    /// Local execution counts.
    pub stats: Stats,
}

/// The distribution of the eigenvectors, seen from this rank.
#[derive(Clone, Copy)]
struct Layout {
    dist: Distribution,
    /// Process rows and columns.
    shape: (usize, usize),
    coords: (usize, usize),
}

/// Position of a local column: its local tile column, and the column in it.
type Position = (usize, usize);

impl Layout {
    /// Index of a local tile in its matrix.
    fn at(&self, i: usize, j: usize) -> usize {
        i + j * self.dist.rows.local_tiles()
    }

    /// Global rows of a local tile row.
    fn tile_rows(&self, i: usize) -> Range<usize> {
        let rows = self.dist.rows;
        rows.tile_range(rows.global_tile(i).expect("local tile row"))
            .expect("tile in range")
    }

    /// Global columns of a local tile column.
    fn tile_columns(&self, j: usize) -> Range<usize> {
        let cols = self.dist.cols;
        cols.tile_range(cols.global_tile(j).expect("local tile column"))
            .expect("tile in range")
    }

    /// Place of a global column owned by this rank.
    fn position(&self, column: usize) -> Position {
        let cols = self.dist.cols;
        let (tile, inside) = cols.split_element(column).expect("column in range");
        (cols.local_tile(tile).expect("local column"), inside)
    }

    /// Rank in the full communicator of the owner of a tile.
    fn owner(&self, i: usize, j: usize) -> usize {
        let r = self.dist.rows.tile_owner(i).expect("tile owner");
        let c = self.dist.cols.tile_owner(j).expect("tile owner");
        r * self.shape.1 + c
    }

    fn rank(&self) -> usize {
        self.coords.0 * self.shape.1 + self.coords.1
    }
}

/// Communicators and buffers of one merge at a time. The buffers are sized when
/// they are written.
struct Slot<'env, T> {
    row: Chain<Communicator<'env>>,
    col: Chain<Communicator<'env>>,
    full: Chain<Communicator<'env>>,
    /// Messages to and from each process column, for each local tile row.
    outgoing: Vec<Vec<Data<Vec<T>>>>,
    incoming: Vec<Vec<Data<Vec<T>>>>,
    /// Factors of two steps of the product, by local tile row and column.
    left: [Vec<Data<Vec<T>>>; 2],
    right: [Vec<Data<Vec<T>>>; 2],
    /// Workspaces of the gang.
    parts: Vec<Data<Part<T>>>,
    reduced: Data<Vec<T>>,
}

struct Solver<'env, T> {
    layout: Layout,
    row_sizes: Vec<usize>,
    col_sizes: Vec<usize>,
    /// Eigenvectors of the subproblems.
    e0: Vec<Handle<'env, T>>,
    /// The same with arranged columns.
    e1: Vec<Handle<'env, T>>,
    /// Eigenvectors of the rank-one problems, finally the sorted result.
    e2: Vec<Handle<'env, T>>,
    slots: Vec<Slot<'env, T>>,
}

/// One merge of two neighbouring subproblems.
#[derive(Clone)]
struct Merge<T> {
    slot: usize,
    /// Global tiles.
    tiles: Range<usize>,
    /// Global elements.
    elements: Range<usize>,
    /// First global element of the lower subproblem.
    split: usize,
    local_rows: Range<usize>,
    local_cols: Range<usize>,
    /// The solutions of the two subproblems and of the merged one.
    upper: Data<System<T>>,
    lower: Data<System<T>>,
    system: Data<System<T>>,
    /// The rows of `e0` at the split, by tile.
    z: Vec<Data<Vec<T>>>,
    plan: Data<Plan<T>>,
}

impl<T> Merge<T> {
    /// Local columns of the merge before those of local tile column `j`.
    fn local_offset(&self, layout: &Layout, j: usize) -> usize {
        let before = |x| layout.dist.cols.local_element_prefix(x);
        before(layout.tile_columns(j).start) - before(self.elements.start)
    }

    /// How many columns of local tile column `j` are not deflated.
    fn kept_in(&self, layout: &Layout, plan: &Plan<T>, j: usize) -> usize {
        let kept = plan.local_kept.saturating_sub(self.local_offset(layout, j));
        kept.min(layout.tile_columns(j).len())
    }
}

/// The local tiles of the diagonal block of a merge.
fn block<'a, 'env, T>(
    layout: &Layout,
    matrix: &'a [Handle<'env, T>],
    merge: &Merge<T>,
) -> impl Iterator<Item = &'a Handle<'env, T>> + use<'a, 'env, T> {
    let (layout, rows) = (*layout, merge.local_rows.clone());
    merge
        .local_cols
        .clone()
        .flat_map(move |j| rows.clone().map(move |i| &matrix[layout.at(i, j)]))
}

/// An inner node of the tree: a merge of `tiles` split at the tile `split`.
struct Node {
    tiles: Range<usize>,
    split: usize,
    depth: usize,
}

/// The merges for a number of tiles, deeper levels first.
fn merge_tree(tiles: usize) -> Vec<Node> {
    fn visit(tiles: Range<usize>, depth: usize, nodes: &mut Vec<Node>) {
        if tiles.len() < 2 {
            return;
        }
        let split = (tiles.start + tiles.end).div_ceil(2);
        visit(tiles.start..split, depth + 1, nodes);
        visit(split..tiles.end, depth + 1, nodes);
        nodes.push(Node {
            tiles,
            split,
            depth,
        });
    }
    let mut nodes = Vec::new();
    visit(0..tiles, 0, &mut nodes);
    nodes.sort_by_key(|node| std::cmp::Reverse(node.depth));
    nodes
}

/// Compute all eigenvalues and eigenvectors of the real symmetric tridiagonal
/// matrix with the given diagonal and off-diagonal entries, for example from
/// [`band_to_tridiagonal`](crate::band_to_tridiagonal).
///
/// Every rank passes the same `diagonal` (`n` entries) and `off_diagonal`
/// (`n - 1`). Column `j` of `eigenvectors`, which is overwritten, becomes the
/// eigenvector of the `j`-th eigenvalue in ascending order. The computation is
/// real; for complex `T` the result is converted at the end.
///
/// The result does not depend on the number of workers, provided the MPI
/// library reduces reproducibly.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if the lengths do not match, if an entry is not finite, or if the
/// matrix is not square with tiles meeting on the diagonal or not distributed
/// over `grid`. A tile whose eigenvalues do not converge ends the run in the
/// same way as an MPI error.
pub fn tridiagonal_eigen<T: EigenvectorScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    diagonal: &[T::Float],
    off_diagonal: &[T::Float],
    eigenvectors: &mut MatrixMut<'_, T>,
) -> TridiagonalEigen<T::Float> {
    let dist = eigenvectors.distribution();
    assert_square(dist.rows, dist.cols);
    assert_on_grid(dist.rows, dist.cols, grid);
    let n = dist.rows.len();
    assert_eq!(diagonal.len(), n, "diagonal has the wrong length");
    assert_eq!(
        off_diagonal.len(),
        n.saturating_sub(1),
        "off-diagonal has the wrong length"
    );
    if n == 0 {
        return TridiagonalEigen {
            eigenvalues: Vec::new(),
            stats: Stats::default(),
        };
    }

    // The deflation criterion and the squares in the norms need a matrix of
    // norm about one. DLA-Future leaves the scaling to the caller.
    let scale = scale_of(diagonal.iter().chain(off_diagonal).copied());
    let mut d: Vec<_> = diagonal.iter().map(|&x| x * scale).collect();
    let e: Vec<_> = off_diagonal.iter().map(|&x| x * scale).collect();
    // Cuppen's decomposition (LAPACK working note 69).
    for k in 1..dist.rows.tiles() {
        let split = dist.rows.tile_range(k).expect("tile in range").start;
        d[split - 1] -= e[split - 1].magnitude();
        d[split] -= e[split - 1].magnitude();
    }

    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let layout = Layout {
        dist,
        shape: (nr as usize, nc as usize),
        coords: (r as usize, c as usize),
    };
    let mut e0 = Matrix::new(dist, <T::Float as Real>::ZERO);
    let mut e1 = Matrix::new(dist, <T::Float as Real>::ZERO);
    // A real result is computed in place.
    let mut real = T::COMPLEX.then(|| Matrix::new(dist, <T::Float as Real>::ZERO));
    let (e2, converted) = match &mut real {
        Some(real) => (
            real.view_mut(),
            eigenvectors.submatrix_mut(0..n, 0..n).into_tiles(),
        ),
        None => {
            let local = T::as_float(eigenvectors.local_mut()).expect("real scalar");
            (MatrixMut::from_local(dist, local), Vec::new())
        }
    };
    let tiles = [e0.view_mut(), e1.view_mut(), e2].map(MatrixMut::into_tiles);

    let mut eigenvalues = Vec::new();
    let output = &mut eigenvalues;
    let options = grid.flow_options(options);
    let stats = run(exec, options, move |f| {
        let [e0, e1, e2] = tiles.map(|x| x.into_iter().map(|x| f.register(x)).collect::<Vec<_>>());
        let converted: Vec<_> = converted.into_iter().map(|x| f.register(x)).collect();
        let result = e2.clone();
        let system = submit(f, grid, layout, d, e, [e0, e1, e2]);
        for (source, target) in result.iter().zip(&converted) {
            convert(f, source, target);
        }
        let system = f.wait(&system);
        output.extend(system.order.iter().map(|&j| system.values[j] / scale));
    });
    TridiagonalEigen { eigenvalues, stats }
}

/// A power of two which brings the largest entry into `[1, 2)`, unless
/// that entry is subnormal.
fn scale_of<T: SolverReal>(entries: impl Iterator<Item = T>) -> T {
    let mut largest = T::ZERO;
    for x in entries {
        // The product is NaN for infinities and NaN.
        assert!(x * T::ZERO == T::ZERO, "matrix entries must be finite");
        largest = largest.max_value(x.magnitude());
    }
    let mut scale = T::ONE;
    if largest == T::ZERO {
        return scale;
    }
    while largest * scale >= T::TWO {
        scale *= T::HALF;
    }
    while largest * scale < T::ONE && scale < T::LARGE {
        scale *= T::TWO;
    }
    scale
}

fn convert<'env, T: EigenvectorScalar>(
    f: &mut Flow<'_, 'env>,
    source: &Handle<'env, T::Float>,
    target: &Handle<'env, T>,
) {
    let (input, output) = (source.clone(), target.clone());
    f.task(
        Priority::Normal,
        &[source.read(), target.write()],
        move |ctx| {
            let input = ctx.read(&input);
            let input = input.try_read().expect("unlocked tile");
            let output = ctx.write(&output);
            let mut output = output.try_write().expect("unlocked tile");
            for j in 0..input.ncols() {
                for i in 0..input.nrows() {
                    output[(i, j)] = T::from_float(input[(i, j)]);
                }
            }
        },
    );
}

/// The program of this rank, a part of one program for all ranks. `d` and `e`
/// describe the matrix after Cuppen's decomposition.
fn submit<'env, T: SolverReal>(
    f: &mut Flow<'_, 'env>,
    grid: &Grid<'env>,
    layout: Layout,
    d: Vec<T>,
    e: Vec<T>,
    [e0, e1, e2]: [Vec<Handle<'env, T>>; 3],
) -> Data<System<T>> {
    let (rows, cols) = (layout.dist.rows, layout.dist.cols);
    let nt = rows.tiles();
    let tree = merge_tree(nt);
    let pipelines = match grid.pipelines(f, SLOTS.min(nt.div_ceil(2))) {
        Ok(pipelines) => pipelines,
        Err(error) => panic!("{error}"),
    };
    let (row_sizes, col_sizes) = (local_sizes(rows), local_sizes(cols));
    let slots = pipelines
        .row
        .into_iter()
        .zip(pipelines.col)
        .zip(pipelines.full)
        .map(|((row, col), full)| {
            let mut buffers = |count: usize| -> Vec<Data<Vec<T>>> {
                (0..count).map(|_| f.register(Vec::new())).collect()
            };
            let (m, n) = (row_sizes.len(), col_sizes.len());
            Slot {
                row,
                col,
                full,
                outgoing: (0..layout.shape.1).map(|_| buffers(m)).collect(),
                incoming: (0..layout.shape.1).map(|_| buffers(m)).collect(),
                left: [buffers(m), buffers(m)],
                right: [buffers(n), buffers(n)],
                reduced: buffers(1).remove(0),
                parts: (0..n).map(|_| f.register(Part::default())).collect(),
            }
        })
        .collect();
    let solver = Rc::new(Solver {
        layout,
        row_sizes,
        col_sizes,
        e0,
        e1,
        e2,
        slots,
    });

    let (d, e) = (Arc::new(d), Arc::new(e));
    // The current solution covering each tile, stored at its first tile.
    let mut systems: Vec<_> = (0..nt)
        .map(|k| solver.solve_leaf(f, k, d.clone(), e.clone()))
        .collect();
    let mut slot = 0;
    let mut depth = None;
    let mut last = None;
    for node in tree {
        // Merges of one level take turns.
        slot = if depth == Some(node.depth) {
            (slot + 1) % solver.slots.len()
        } else {
            0
        };
        depth = Some(node.depth);
        let first = |k: usize| rows.tile_range(k).expect("tile in range").start;
        let elements =
            first(node.tiles.start)..rows.tile_range(node.tiles.end - 1).expect("tile").end;
        let local = |axis: crate::Axis| {
            axis.local_tile_prefix(node.tiles.start)..axis.local_tile_prefix(node.tiles.end)
        };
        let merge = Rc::new(Merge {
            slot,
            elements,
            split: first(node.split),
            local_rows: local(rows),
            local_cols: local(cols),
            upper: systems[node.tiles.start].clone(),
            lower: systems[node.split].clone(),
            system: f.register(System::default()),
            z: node.tiles.clone().map(|_| f.register(Vec::new())).collect(),
            plan: f.register(Plan::default()),
            tiles: node.tiles.clone(),
        });
        solver.plan_merge(f, &merge, node.split, e[merge.split - 1]);
        solver.rotate_columns(f, &merge);
        solver.arrange_columns(f, &merge);
        solver.solve_rank_one(f, &merge);
        solver.multiply(f, &merge);
        systems[node.tiles.start] = merge.system.clone();
        last = Some(merge);
    }
    let system = systems.swap_remove(0);
    solver.sort_columns(f, last.map_or(0, |merge| merge.slot), &system);
    system
}

impl<'env, T: SolverReal> Solver<'env, T> {
    /// Solve diagonal tile `k` on its owner and send the eigenvalues to all.
    fn solve_leaf(
        &self,
        f: &mut Flow<'_, 'env>,
        k: usize,
        d: Arc<Vec<T>>,
        e: Arc<Vec<T>>,
    ) -> Data<System<T>> {
        let system = f.register(System::default());
        let Distribution { rows, cols } = self.layout.dist;
        let range = rows.tile_range(k).expect("tile in range");
        let n = range.len();
        let root = self.layout.owner(k, k);
        if let (Some(i), Some(j)) = (rows.local_tile(k), cols.local_tile(k)) {
            let target = &self.e0[self.layout.at(i, j)];
            let (output, values) = (target.clone(), system.clone());
            f.task(
                Priority::High,
                &[target.write(), system.write()],
                move |ctx| {
                    let tile = ctx.write(&output);
                    let mut tile = tile.try_write().expect("unlocked tile");
                    // colmat wants the off-diagonal as long as the diagonal.
                    let mut off_diagonal = vec![T::ZERO; n];
                    off_diagonal[..n - 1].copy_from_slice(&e[range.start..range.end - 1]);
                    let mut eigenvalues = vec![T::ZERO; n];
                    let mut memory = MemBuffer::new(tridiagonal_self_adjoint_evd_scratch::<T>(
                        n,
                        ComputeEigenvectors::Yes,
                        ParShape::Seq,
                        Default::default(),
                    ));
                    tridiagonal_self_adjoint_evd(
                        DiagRef::from_slice(&d[range]),
                        DiagRef::from_slice(&off_diagonal),
                        DiagMut::from_slice_mut(&mut eigenvalues),
                        Some(tile.as_mut()),
                        Par::Seq,
                        MemStack::new(&mut memory),
                        Default::default(),
                    )
                    .expect("eigenvalues of a diagonal tile converge");
                    ctx.write(&values).values = eigenvalues;
                },
            );
        }
        let (input, output) = (system.clone(), system.clone());
        let is_root = root == self.layout.rank();
        f.comm(
            &self.slots[k % self.slots.len()].full,
            Use::Exclusive,
            &[system.write()],
            move |comm, ctx| {
                let values = if is_root {
                    std::mem::take(&mut ctx.write(&input).values)
                } else {
                    vec![T::ZERO; n]
                };
                comm.broadcast(root as i32, values)
            },
            move |request, ctx| {
                *ctx.write(&output) = System {
                    values: request.into_buffer(),
                    order: (0..n).collect(),
                };
            },
        );
        system
    }

    /// Collect the update vector on all ranks and deflate.
    fn plan_merge(&self, f: &mut Flow<'_, 'env>, merge: &Merge<T>, split: usize, rho: T) {
        let Distribution { rows, cols } = self.layout.dist;
        for (k, z) in merge.tiles.clone().zip(&merge.z) {
            // The last row of the upper, or the first row of the lower part.
            let row = if k < split { split - 1 } else { split };
            let root = self.layout.owner(row, k);
            let source = rows
                .local_tile(row)
                .zip(cols.local_tile(k))
                .map(|(i, j)| self.e0[self.layout.at(i, j)].clone());
            let mut accesses = vec![z.write()];
            accesses.extend(source.iter().map(Data::read));
            let (input, output) = (source.clone(), z.clone());
            let len = cols.tile_range(k).expect("tile in range").len();
            f.comm(
                &self.slots[merge.slot].full,
                Use::Exclusive,
                &accesses,
                move |comm, ctx| {
                    let packed = if let Some(input) = &input {
                        let tile = ctx.read(input);
                        let tile = tile.try_read().expect("unlocked tile");
                        let row = if k < split { tile.nrows() - 1 } else { 0 };
                        (0..len).map(|j| tile[(row, j)]).collect()
                    } else {
                        vec![T::ZERO; len]
                    };
                    comm.broadcast(root as i32, packed)
                },
                move |request, ctx| *ctx.write(&output) = request.into_buffer(),
            );
        }
        let mut accesses: Vec<_> = merge.z.iter().map(Data::read).collect();
        accesses.extend([merge.upper.read(), merge.lower.read(), merge.plan.write()]);
        let (merge_, layout) = (merge.clone(), self.layout);
        f.task(Priority::High, &accesses, move |ctx| {
            let z = merge_.z.iter().flat_map(|z| ctx.read(z).clone()).collect();
            let owners: Vec<_> = merge_
                .elements
                .clone()
                .map(|j| layout.dist.cols.element_owner(j).expect("column owner"))
                .collect();
            *ctx.write(&merge_.plan) = Plan::new(
                rho,
                &ctx.read(&merge_.upper),
                &ctx.read(&merge_.lower),
                z,
                &owners,
                layout.shape.1,
                layout.coords.1,
            );
        });
    }
}

#[cfg(test)]
mod tests;
