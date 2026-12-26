// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/multiplication/general/impl.h (`callNN`,
// distributed) and include/dlaf/multiplication/hermitian/impl.h (`call_LL`,
// distributed) in DLA-Future at 09fe442. The conjugate-transposed product
// `A^H B` and the column scaling are new.

//! Distributed matrix products on one process grid.
//!
//! The three products write `C = alpha op(A) B + beta C` and agree with a dense
//! reference within rounding error. Results are bitwise equal for any number of
//! workers on the same process grid and in serial, parallel and mixed mode,
//! given an MPI library whose reductions are repeatable. Only
//! [`gemm_adjoint_left`] performs a reduction; the others have no reduction.

use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::{
        matmul,
        triangular::{self, BlockStructure},
    },
    traits::{
        ComplexField,
        math_utils::{add, mul, mul_real},
    },
};
use dlinalg_flow::{Flow, Options, Priority, Stats, run};
use threadteam::Exec;

use crate::{
    Axis, MatrixMut, PanelAxis, broadcast_panel,
    mpi::Grid,
    tile_tasks::{
        Buffer, Handle, assert_aligned, assert_on_grid, assert_square, local_sizes, update0,
        update1, update2, workspace_slots,
    },
    triangular::reduce,
};

/// Scalars supported by the products: `f32`, `f64`, `c32` and `c64`.
pub trait ProductScalar:
    crate::mpi::Scalar + ComplexField<Real: crate::mpi::Scalar + Send + Sync> + Send + Sync + 'static
{
}

impl<T> ProductScalar for T where
    T: crate::mpi::Scalar
        + ComplexField<Real: crate::mpi::Scalar + Send + Sync>
        + Send
        + Sync
        + 'static
{
}

fn assert_same_tiles(a: Axis, b: Axis) {
    assert!(
        a.len() == b.len()
            && a.tiles() == b.tiles()
            && (0..a.tiles()).all(|k| a.tile_range(k) == b.tile_range(k)),
        "inner tiles do not match"
    );
}

fn scale_tile<T: ProductScalar>(mut tile: MatMut<'_, T>, beta: T) {
    if beta == T::zero_impl() {
        tile.fill(T::zero_impl());
    } else if beta != T::one_impl() {
        for j in 0..tile.ncols() {
            for i in 0..tile.nrows() {
                let value = tile[(i, j)];
                tile[(i, j)] = mul(&value, &beta);
            }
        }
    }
}

fn scale_lower_tile<T: ProductScalar>(mut tile: MatMut<'_, T>, beta: T) {
    if beta == T::zero_impl() {
        for j in 0..tile.ncols() {
            for i in j..tile.nrows() {
                tile[(i, j)] = T::zero_impl();
            }
        }
    } else if beta != T::one_impl() {
        for j in 0..tile.ncols() {
            for i in j..tile.nrows() {
                let value = tile[(i, j)];
                tile[(i, j)] = mul(&value, &beta);
            }
        }
    }
}

fn scale_update<'env, T: ProductScalar>(
    f: &mut Flow<'_, 'env>,
    tile: &Handle<'env, T>,
    beta: T,
    lower: bool,
) {
    update0(f, Priority::Normal, tile, move |mut view| {
        if lower {
            scale_lower_tile(view.as_mut(), beta);
        } else {
            scale_tile(view.as_mut(), beta);
        }
    });
}

/// `c = alpha a b + (beta c if first, else c)`.
fn gemm_tile<T: ProductScalar>(
    mut c: MatMut<'_, T>,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    alpha: T,
    beta: T,
    first: bool,
) {
    let apply = |c: MatMut<'_, T>, accum: Accum| {
        matmul(c, accum, a, b, alpha, Par::Seq);
    };
    if first && beta == T::zero_impl() {
        apply(c.as_mut(), Accum::Replace);
    } else {
        if first && beta != T::one_impl() {
            scale_tile(c.as_mut(), beta);
        }
        apply(c.as_mut(), Accum::Add);
    }
}

/// `c = alpha a b + (beta c if first, else c)` for Hermitian `a` given by its
/// lower triangle.
fn hemm_tile<T: ProductScalar>(
    mut c: MatMut<'_, T>,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    alpha: T,
    beta: T,
    first: bool,
) {
    use BlockStructure::{Rectangular, StrictTriangularUpper, TriangularLower};
    let first_accum = if first && beta == T::zero_impl() {
        Accum::Replace
    } else {
        if first && beta != T::one_impl() {
            scale_tile(c.as_mut(), beta);
        }
        Accum::Add
    };
    triangular::matmul(
        c.as_mut(),
        Rectangular,
        first_accum,
        a,
        TriangularLower,
        b,
        Rectangular,
        alpha,
        Par::Seq,
    );
    triangular::matmul(
        c.as_mut(),
        Rectangular,
        Accum::Add,
        a.adjoint(),
        StrictTriangularUpper,
        b,
        Rectangular,
        alpha,
        Par::Seq,
    );
}

/// `sum += alpha a^H b`, or only the lower triangle of the square `sum`.
fn add_adjoint_tile<T: ProductScalar>(
    mut sum: MatMut<'_, T>,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    alpha: T,
    lower: bool,
) {
    if lower {
        triangular::matmul(
            sum.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Add,
            a.adjoint(),
            BlockStructure::Rectangular,
            b,
            BlockStructure::Rectangular,
            alpha,
            Par::Seq,
        );
    } else {
        matmul(sum, Accum::Add, a.adjoint(), b, alpha, Par::Seq);
    }
}

fn combine_tile<T: ProductScalar>(
    mut c: MatMut<'_, T>,
    partial: MatRef<'_, T>,
    beta: T,
    lower: bool,
) {
    let (rows, cols) = (c.nrows(), c.ncols());
    for j in 0..cols {
        let start = if lower { j } else { 0 };
        for i in start..rows {
            let value = partial[(i, j)];
            let result = if beta == T::zero_impl() {
                value
            } else if beta == T::one_impl() {
                add(&c[(i, j)], &value)
            } else {
                add(&mul(&c[(i, j)], &beta), &value)
            };
            c[(i, j)] = result;
        }
    }
}

fn add_tile<T: ProductScalar>(mut c: MatMut<'_, T>, sum: MatRef<'_, T>) {
    for j in 0..c.ncols() {
        for i in 0..c.nrows() {
            let value = sum[(i, j)];
            c[(i, j)] = add(&c[(i, j)], &value);
        }
    }
}

struct GeneralWorkspace<B> {
    a: Vec<B>,
    b: Vec<B>,
}

/// `C = alpha A B + beta C` for rectangular `A` (`m x k`), `B` (`k x n`) and
/// `C` (`m x n`).
///
/// The rows of `A` and `C` must have the same tiles on the same ranks, the
/// columns of `B` and `C` must, and the columns of `A` and rows of `B` must
/// have the same global tiles. The inputs are not modified. A zero inner
/// dimension scales `C` by `beta`. If `beta` is zero, `C` is not read, so it
/// may contain NaN.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if the shapes or tile partitions do not match, or if a matrix is not
/// distributed over `grid`.
#[allow(clippy::too_many_arguments)]
pub fn gemm<T: ProductScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    alpha: T,
    a: &mut MatrixMut<'_, T>,
    b: &mut MatrixMut<'_, T>,
    beta: T,
    c: &mut MatrixMut<'_, T>,
) -> Stats {
    let (da, db, dc) = (a.distribution(), b.distribution(), c.distribution());
    let (m, k, n) = (da.rows.len(), da.cols.len(), db.cols.len());
    assert_eq!(db.rows.len(), k, "inner dimensions differ");
    assert_eq!(dc.rows.len(), m, "result rows differ from A");
    assert_eq!(dc.cols.len(), n, "result columns differ from B");
    assert_on_grid(da.rows, da.cols, grid);
    assert_on_grid(db.rows, db.cols, grid);
    assert_on_grid(dc.rows, dc.cols, grid);
    assert_aligned(da.rows, dc.rows);
    assert_aligned(db.cols, dc.cols);
    assert_same_tiles(da.cols, db.rows);

    let options = grid.flow_options(options);
    if m == 0 || n == 0 {
        return run(exec, options, |_| {});
    }
    let kt = da.cols.tiles();
    let (widths, slots) = workspace_slots(da.cols);
    let a_sizes = local_sizes(da.rows);
    let b_sizes = local_sizes(db.cols);
    let mut workspaces: Vec<GeneralWorkspace<Buffer<T>>> = widths
        .iter()
        .map(|&w| GeneralWorkspace {
            a: a_sizes.iter().map(|&h| Buffer::new(h, w)).collect(),
            b: b_sizes.iter().map(|&n| Buffer::new(w, n)).collect(),
        })
        .collect();

    let a_tiles = a.submatrix_mut(0..m, 0..k).into_tiles();
    let b_tiles = b.submatrix_mut(0..k, 0..n).into_tiles();
    let c_tiles = c.submatrix_mut(0..m, 0..n).into_tiles();
    let workspaces = &mut workspaces;
    run(exec, options, move |f| {
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let a_tiles: Vec<_> = a_tiles.into_iter().map(|t| f.register(t)).collect();
        let b_tiles: Vec<_> = b_tiles.into_iter().map(|t| f.register(t)).collect();
        let c_tiles: Vec<_> = c_tiles.into_iter().map(|t| f.register(t)).collect();
        let workspaces: Vec<GeneralWorkspace<Handle<'_, T>>> = workspaces
            .iter_mut()
            .map(|w| GeneralWorkspace {
                a: w.a.iter_mut().map(|b| b.register(f)).collect(),
                b: w.b.iter_mut().map(|b| b.register(f)).collect(),
            })
            .collect();
        let (r, c_coord) = grid.coords();
        let (r, c_coord) = (r as usize, c_coord as usize);
        let local_rows_a = da.rows.local_tiles();
        let local_rows_b = db.rows.local_tiles();
        let local_rows_c = dc.rows.local_tiles();
        let local_cols_b = db.cols.local_tiles();
        let local_cols_c = dc.cols.local_tiles();

        if kt == 0 {
            if beta != T::one_impl() {
                for j in 0..local_cols_c {
                    for i in 0..local_rows_c {
                        scale_update(f, &c_tiles[i + j * local_rows_c], beta, false);
                    }
                }
            }
            return;
        }

        for step in 0..kt {
            let ws = &workspaces[slots[step]];
            let kc = da.cols.tile_owner(step).expect("tile owner");
            let kr = db.rows.tile_owner(step).expect("tile owner");

            let a_panel: Vec<_> = (0..local_rows_a)
                .map(|i| {
                    if c_coord == kc {
                        let lk = da.cols.local_tile(step).expect("local tile");
                        a_tiles[i + lk * local_rows_a].clone()
                    } else {
                        ws.a[i].clone()
                    }
                })
                .collect();
            broadcast_panel(
                f,
                &pipelines,
                0,
                PanelAxis::Column,
                kc as i32,
                c_coord as i32,
                &a_panel,
            );

            let b_panel: Vec<_> = (0..local_cols_b)
                .map(|j| {
                    if r == kr {
                        let lr = db.rows.local_tile(step).expect("local tile");
                        b_tiles[lr + j * local_rows_b].clone()
                    } else {
                        ws.b[j].clone()
                    }
                })
                .collect();
            broadcast_panel(
                f,
                &pipelines,
                0,
                PanelAxis::Row,
                kr as i32,
                r as i32,
                &b_panel,
            );

            let first = step == 0;
            for j in 0..local_cols_c {
                for i in 0..local_rows_c {
                    update2(
                        f,
                        Priority::Normal,
                        &a_panel[i],
                        &b_panel[j],
                        &c_tiles[i + j * local_rows_c],
                        move |a, b, c| gemm_tile(c, a, b, alpha, beta, first),
                    );
                }
            }
        }
    })
}

struct HermitianWorkspace<B> {
    a: Vec<B>,
    b: Vec<B>,
    sum: Vec<B>,
}

/// `C = alpha A B + beta C` with Hermitian `A`, given by its lower triangle,
/// and rectangular `B` (`m x n`) and `C` (`m x n`).
///
/// The strict upper triangle of `A` is never read, so it may contain NaN.
/// The rows of `B` and `C` must have the same tiles on the same ranks as the
/// rows of `A`; the columns of `B` and `C` must have the same tiles on the
/// same ranks. The inputs are not modified. If `beta` is zero, `C` is not
/// read, so it may contain NaN.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if the shapes or tile distributions do not match, `A` is not square
/// with tiles meeting on the diagonal, or a matrix is not distributed over
/// `grid`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_hermitian<T: ProductScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    alpha: T,
    a: &mut MatrixMut<'_, T>,
    b: &mut MatrixMut<'_, T>,
    beta: T,
    c: &mut MatrixMut<'_, T>,
) -> Stats {
    let (da, db, dc) = (a.distribution(), b.distribution(), c.distribution());
    let m = da.rows.len();
    let n = db.cols.len();
    assert_eq!(da.cols.len(), m, "A must be square");
    assert_eq!(db.rows.len(), m, "B rows differ from A");
    assert_eq!(dc.rows.len(), m, "result rows differ from A");
    assert_eq!(dc.cols.len(), n, "result columns differ from B");
    assert_square(da.rows, da.cols);
    assert_on_grid(da.rows, da.cols, grid);
    assert_on_grid(db.rows, db.cols, grid);
    assert_on_grid(dc.rows, dc.cols, grid);
    assert_aligned(da.rows, db.rows);
    assert_aligned(db.rows, dc.rows);
    assert_aligned(db.cols, dc.cols);

    let options = grid.flow_options(options);
    if m == 0 || n == 0 {
        return run(exec, options, |_| {});
    }
    let nt = da.rows.tiles();
    let (widths, slots) = workspace_slots(da.rows);
    let row_sizes = local_sizes(da.rows);
    let col_sizes = local_sizes(db.cols);
    let mut workspaces: Vec<HermitianWorkspace<Buffer<T>>> = widths
        .iter()
        .map(|&w| HermitianWorkspace {
            a: row_sizes.iter().map(|&h| Buffer::new(h, w)).collect(),
            b: col_sizes.iter().map(|&n| Buffer::new(w, n)).collect(),
            sum: col_sizes.iter().map(|&n| Buffer::new(w, n)).collect(),
        })
        .collect();

    let a_tiles = a.submatrix_mut(0..m, 0..m).into_tiles();
    let b_tiles = b.submatrix_mut(0..m, 0..n).into_tiles();
    let c_tiles = c.submatrix_mut(0..m, 0..n).into_tiles();
    let workspaces = &mut workspaces;
    run(exec, options, move |f| {
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let a_tiles: Vec<_> = a_tiles.into_iter().map(|t| f.register(t)).collect();
        let b_tiles: Vec<_> = b_tiles.into_iter().map(|t| f.register(t)).collect();
        let c_tiles: Vec<_> = c_tiles.into_iter().map(|t| f.register(t)).collect();
        let workspaces: Vec<HermitianWorkspace<Handle<'_, T>>> = workspaces
            .iter_mut()
            .map(|w| HermitianWorkspace {
                a: w.a.iter_mut().map(|b| b.register(f)).collect(),
                b: w.b.iter_mut().map(|b| b.register(f)).collect(),
                sum: w.sum.iter_mut().map(|b| b.register(f)).collect(),
            })
            .collect();
        let (nr, _) = grid.shape();
        let (r, c_coord) = grid.coords();
        let (r, c_coord) = (r as usize, c_coord as usize);
        let local_rows = da.rows.local_tiles();
        let local_cols_b = db.cols.local_tiles();
        let local_cols_c = dc.cols.local_tiles();

        for step in 0..nt {
            let ws = &workspaces[slots[step]];
            let kr = da.rows.tile_owner(step).expect("tile owner");
            let kc = da.cols.tile_owner(step).expect("tile owner");
            let row_step = da.rows.local_tile_prefix(step);
            let below = da.rows.local_tile_prefix(step + 1);

            let a_panel: Vec<_> = (row_step..local_rows)
                .map(|i| {
                    if c_coord == kc {
                        let lk = da.cols.local_tile(step).expect("local tile");
                        a_tiles[i + lk * local_rows].clone()
                    } else {
                        ws.a[i].clone()
                    }
                })
                .collect();
            broadcast_panel(
                f,
                &pipelines,
                0,
                PanelAxis::Column,
                kc as i32,
                c_coord as i32,
                &a_panel,
            );

            let b_panel: Vec<_> = (0..local_cols_b)
                .map(|j| {
                    if r == kr {
                        let lr = db.rows.local_tile(step).expect("local tile");
                        b_tiles[lr + j * local_rows].clone()
                    } else {
                        ws.b[j].clone()
                    }
                })
                .collect();
            broadcast_panel(
                f,
                &pipelines,
                0,
                PanelAxis::Row,
                kr as i32,
                r as i32,
                &b_panel,
            );

            let first = step == 0;
            if r == kr {
                let l_loc = da.rows.local_tile(step).expect("local diagonal tile");
                let diagonal = &a_panel[l_loc - row_step];
                for j in 0..local_cols_c {
                    update2(
                        f,
                        Priority::High,
                        diagonal,
                        &b_panel[j],
                        &c_tiles[l_loc + j * local_rows],
                        move |a, b, c| hemm_tile(c, a, b, alpha, beta, first),
                    );
                }
            }

            for i in below..local_rows {
                let a_tile = &a_panel[i - row_step];
                for j in 0..local_cols_c {
                    update2(
                        f,
                        Priority::Normal,
                        a_tile,
                        &b_panel[j],
                        &c_tiles[i + j * local_rows],
                        move |a, b, c| gemm_tile(c, a, b, alpha, beta, first),
                    );
                }
            }

            if step + 1 < nt {
                let is_root = r == kr;
                let l_loc = is_root.then(|| da.rows.local_tile(step).expect("diagonal tile"));
                for j in 0..local_cols_c {
                    let sum = &ws.sum[j];
                    update0(f, Priority::Normal, sum, |mut view| {
                        view.fill(T::zero_impl());
                    });
                    for i in below..local_rows {
                        update2(
                            f,
                            Priority::Normal,
                            &a_panel[i - row_step],
                            &b_tiles[i + j * local_rows],
                            sum,
                            move |a, b, sum| add_adjoint_tile(sum, a, b, alpha, false),
                        );
                    }
                    if nr != 1 {
                        reduce(f, &pipelines, kr as i32, is_root, sum);
                    }
                    if let Some(l_loc) = l_loc {
                        update1(
                            f,
                            Priority::High,
                            sum,
                            &c_tiles[l_loc + j * local_rows],
                            move |sum, c| add_tile(c, sum),
                        );
                    }
                }
            }
        }
    })
}

struct AdjointWorkspace<B> {
    a: Vec<B>,
    partial: Vec<B>,
}

/// `C = alpha A^H B + beta C`, with `A` (`k x m`), `B` (`k x n`) and `C`
/// (`m x n`).
///
/// `A` stays in place: its block columns are broadcast along the process rows,
/// multiplied locally with `B`, and the partial products are reduced along the
/// process columns into the owner of each tile of `C`. The rows of `A` and `B`
/// must have the same tiles on the same ranks, the columns of `B` and `C`
/// must, and the columns of `A` and rows of `C` must have the same global
/// tiles. The inputs are not modified. If `beta` is zero, `C` is not read, so
/// it may contain NaN.
///
/// If `lower` is true, `C` must be square and only the lower triangle is
/// computed: upper block tiles are not written and the upper half of diagonal
/// tiles is not written, so `C` may hold a Hermitian result there.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if the shapes or tile partitions do not match, `lower` is true with
/// a non-square `C`, or a matrix is not distributed over `grid`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_adjoint_left<T: ProductScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    alpha: T,
    a: &mut MatrixMut<'_, T>,
    b: &mut MatrixMut<'_, T>,
    beta: T,
    c: &mut MatrixMut<'_, T>,
    lower: bool,
) -> Stats {
    let (da, db, dc) = (a.distribution(), b.distribution(), c.distribution());
    let k = da.rows.len();
    let m = da.cols.len();
    let n = db.cols.len();
    assert_eq!(db.rows.len(), k, "inner dimensions differ");
    assert_eq!(dc.rows.len(), m, "result rows differ from A");
    assert_eq!(dc.cols.len(), n, "result columns differ from B");
    if lower {
        assert_square(dc.rows, dc.cols);
    }
    assert_on_grid(da.rows, da.cols, grid);
    assert_on_grid(db.rows, db.cols, grid);
    assert_on_grid(dc.rows, dc.cols, grid);
    assert_aligned(da.rows, db.rows);
    assert_aligned(db.cols, dc.cols);
    assert_same_tiles(da.cols, dc.rows);

    let options = grid.flow_options(options);
    if m == 0 || n == 0 {
        return run(exec, options, |_| {});
    }
    if k == 0 {
        let local_rows_c = dc.rows.local_tiles();
        let local_cols_c = dc.cols.local_tiles();
        let c_tiles = c.submatrix_mut(0..m, 0..n).into_tiles();
        return run(exec, options, move |f| {
            let c_tiles: Vec<_> = c_tiles.into_iter().map(|t| f.register(t)).collect();
            if beta == T::one_impl() {
                return;
            }
            for j in 0..local_cols_c {
                let gj = dc.cols.global_tile(j).expect("local column tile");
                for i in 0..local_rows_c {
                    let gi = dc.rows.global_tile(i).expect("local row tile");
                    if lower && gi < gj {
                        continue;
                    }
                    let diagonal = lower && gi == gj;
                    scale_update(f, &c_tiles[i + j * local_rows_c], beta, diagonal);
                }
            }
        });
    }

    let pt = da.cols.tiles();
    let (widths, slots) = workspace_slots(da.cols);
    let row_sizes = local_sizes(da.rows);
    let col_sizes = local_sizes(db.cols);
    let mut workspaces: Vec<AdjointWorkspace<Buffer<T>>> = widths
        .iter()
        .map(|&w| AdjointWorkspace {
            a: row_sizes.iter().map(|&h| Buffer::new(h, w)).collect(),
            partial: col_sizes.iter().map(|&n| Buffer::new(w, n)).collect(),
        })
        .collect();

    let a_tiles = a.submatrix_mut(0..k, 0..m).into_tiles();
    let b_tiles = b.submatrix_mut(0..k, 0..n).into_tiles();
    let c_tiles = c.submatrix_mut(0..m, 0..n).into_tiles();
    let workspaces = &mut workspaces;
    run(exec, options, move |f| {
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let a_tiles: Vec<_> = a_tiles.into_iter().map(|t| f.register(t)).collect();
        let b_tiles: Vec<_> = b_tiles.into_iter().map(|t| f.register(t)).collect();
        let c_tiles: Vec<_> = c_tiles.into_iter().map(|t| f.register(t)).collect();
        let workspaces: Vec<AdjointWorkspace<Handle<'_, T>>> = workspaces
            .iter_mut()
            .map(|w| AdjointWorkspace {
                a: w.a.iter_mut().map(|b| b.register(f)).collect(),
                partial: w.partial.iter_mut().map(|b| b.register(f)).collect(),
            })
            .collect();
        let (nr, _) = grid.shape();
        let (r, c_coord) = grid.coords();
        let (r, c_coord) = (r as usize, c_coord as usize);
        let local_rows_a = da.rows.local_tiles();
        let local_rows_b = db.rows.local_tiles();
        let local_rows_c = dc.rows.local_tiles();
        let local_cols_b = db.cols.local_tiles();

        for p in 0..pt {
            let ws = &workspaces[slots[p]];
            let cp = da.cols.tile_owner(p).expect("tile owner");
            let a_panel: Vec<_> = (0..local_rows_a)
                .map(|i| {
                    if c_coord == cp {
                        let lp = da.cols.local_tile(p).expect("local tile");
                        a_tiles[i + lp * local_rows_a].clone()
                    } else {
                        ws.a[i].clone()
                    }
                })
                .collect();
            broadcast_panel(
                f,
                &pipelines,
                0,
                PanelAxis::Column,
                cp as i32,
                c_coord as i32,
                &a_panel,
            );

            let rp = dc.rows.tile_owner(p).expect("tile owner");
            let is_root = r == rp;
            for j in 0..local_cols_b {
                let gj = db.cols.global_tile(j).expect("local column tile");
                if lower && p < gj {
                    continue;
                }
                let diagonal = lower && p == gj;
                let partial = &ws.partial[j];
                update0(f, Priority::Normal, partial, |mut view| {
                    view.fill(T::zero_impl());
                });
                for i in 0..local_rows_a {
                    update2(
                        f,
                        Priority::Normal,
                        &a_panel[i],
                        &b_tiles[i + j * local_rows_b],
                        partial,
                        move |a, b, sum| add_adjoint_tile(sum, a, b, alpha, diagonal),
                    );
                }
                if nr != 1 {
                    reduce(f, &pipelines, rp as i32, is_root, partial);
                }
                if is_root {
                    let lp = dc.rows.local_tile(p).expect("local result row tile");
                    update1(
                        f,
                        Priority::High,
                        partial,
                        &c_tiles[lp + j * local_rows_c],
                        move |partial, c| combine_tile(c, partial, beta, diagonal),
                    );
                }
            }
        }
    })
}

/// Scale column `j` of `matrix` by `factors[j]`, for a real vector replicated
/// on every rank.
///
/// # Panics
/// Panics if `factors` has a length other than the number of matrix columns,
/// or if the matrix is not distributed over `grid`.
pub fn scale_columns<T: ProductScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix: &mut MatrixMut<'_, T>,
    factors: &[T::Real],
) -> Stats {
    let dist = matrix.distribution();
    assert_on_grid(dist.rows, dist.cols, grid);
    assert_eq!(
        factors.len(),
        dist.cols.len(),
        "one factor per matrix column"
    );
    let options = grid.flow_options(options);
    let (m, n) = (dist.rows.len(), dist.cols.len());
    if m == 0 || n == 0 {
        return run(exec, options, |_| {});
    }
    let tiles = matrix.submatrix_mut(0..m, 0..n).into_tiles();
    let cols = dist.cols;
    run(exec, options, move |f| {
        for (index, tile) in tiles.into_iter().enumerate() {
            let local_rows = dist.rows.local_tiles();
            let j = index / local_rows;
            let global = cols.global_tile(j).expect("local column tile");
            let range = cols.tile_range(global).expect("tile in range");
            let ncols = range.len();
            let factors: Vec<T::Real> = factors[range].to_vec();
            let handle = f.register(tile);
            let output = handle.clone();
            f.task(Priority::Normal, &[handle.write()], move |ctx| {
                let tile = ctx.write(&output);
                let mut tile = tile.try_write().expect("unlocked tile");
                for local_col in 0..ncols {
                    let factor = factors[local_col];
                    for i in 0..tile.nrows() {
                        let value = tile[(i, local_col)];
                        tile[(i, local_col)] = mul_real(&value, &factor);
                    }
                }
            });
        }
    })
}
