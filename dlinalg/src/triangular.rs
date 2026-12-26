// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/solver/triangular/impl.h (distributed `call_LLT`
// with `op = ConjTrans`, non-unit diagonal) in DLA-Future at 09fe442.

use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::{matmul::matmul, triangular_solve::solve_upper_triangular_in_place},
    traits::ComplexField,
};
use dlinalg_flow::{Flow, Options, Priority, Stats, Use, run};
use mpi::collective::SystemOperation;
use threadteam::Exec;

use crate::{
    MatrixMut, PanelAxis, broadcast_panel,
    mpi::{Grid, Pipelines, Scalar},
    tile_tasks::{
        Buffer, Handle, assert_aligned, assert_on_grid, assert_square, local_sizes, update0,
        update1, update2, workspace_slots,
    },
};

/// Receive tiles of one step.
struct Workspace<B> {
    /// Block column of `L`, along the local rows.
    panel: Vec<B>,
    /// Partial sums of one block row, along the local columns of `B`.
    sum: Vec<B>,
}

/// Solve `L^H X = B` for `X`, overwriting `matrix_b` with it, where `L` is the
/// lower triangle of `matrix_l` with a non-unit diagonal. The strict upper
/// triangle of `matrix_l` is not read, and `matrix_l` is not modified.
///
/// Both may be submatrices (see [`MatrixMut::submatrix_mut`]). The rows of
/// `matrix_b` must have the same tiles on the same ranks as the rows of
/// `matrix_l`; its columns are unrestricted.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if `matrix_l` is not square with tiles meeting on the diagonal, the
/// rows of the two matrices are not aligned, or either matrix is not
/// distributed over `grid`.
pub fn solve_lower_adjoint<T: Scalar + ComplexField + Send + Sync>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix_l: &mut MatrixMut<'_, T>,
    matrix_b: &mut MatrixMut<'_, T>,
) -> Stats {
    let l = matrix_l.distribution();
    let b = matrix_b.distribution();
    assert_square(l.rows, l.cols);
    assert_aligned(l.rows, b.rows);
    assert_on_grid(l.rows, l.cols, grid);
    assert_on_grid(b.rows, b.cols, grid);

    let (widths, slots) = workspace_slots(l.rows);
    let row_sizes = local_sizes(l.rows);
    let col_sizes = local_sizes(b.cols);
    let mut workspaces: Vec<Workspace<Buffer<T>>> = widths
        .iter()
        .map(|&w| Workspace {
            panel: row_sizes.iter().map(|&h| Buffer::new(h, w)).collect(),
            sum: col_sizes.iter().map(|&n| Buffer::new(w, n)).collect(),
        })
        .collect();

    let options = grid.flow_options(options);
    let workspaces = &mut workspaces;
    // Reborrowing views, because `into_tiles` consumes them.
    let (m, n) = (b.rows.len(), b.cols.len());
    let l_tiles = matrix_l.submatrix_mut(0..m, 0..m).into_tiles();
    let b_tiles = matrix_b.submatrix_mut(0..m, 0..n).into_tiles();
    run(exec, options, move |f| {
        if b.cols.is_empty() {
            return;
        }
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let l_tiles: Vec<_> = l_tiles.into_iter().map(|t| f.register(t)).collect();
        let b_tiles: Vec<_> = b_tiles.into_iter().map(|t| f.register(t)).collect();
        let workspaces: Vec<Workspace<Handle<'_, T>>> = workspaces
            .iter_mut()
            .map(|w| Workspace {
                panel: w.panel.iter_mut().map(|x| x.register(f)).collect(),
                sum: w.sum.iter_mut().map(|x| x.register(f)).collect(),
            })
            .collect();

        let (nr, _) = grid.shape();
        let (r, c) = grid.coords();
        let (r, c) = (r as usize, c as usize);
        let nt = l.rows.tiles();
        let local_rows = l.rows.local_tiles();
        for k in (0..nt).rev() {
            let kr = l.rows.tile_owner(k).expect("tile owner");
            let kc = l.cols.tile_owner(k).expect("tile owner");
            let workspace = &workspaces[slots[k]];
            let row_k = l.rows.local_tile_prefix(k);
            let below = l.rows.local_tile_prefix(k + 1);

            // Block column k of L, from the diagonal down, sent along the rows.
            let panel: Vec<_> = (row_k..local_rows)
                .map(|i| {
                    if kc == c {
                        l_tiles[i + l.cols.local_tile_prefix(k) * local_rows].clone()
                    } else {
                        workspace.panel[i].clone()
                    }
                })
                .collect();
            broadcast_panel(
                f,
                &pipelines,
                0,
                PanelAxis::Column,
                kc as i32,
                c as i32,
                &panel,
            );

            // Sum of L(i,k)^H X(i,:) over the solved block rows i > k.
            let update = k + 1 < nt;
            if update {
                for (j, sum) in workspace.sum.iter().enumerate() {
                    update0(f, Priority::High, sum, |mut s| s.fill(T::zero_impl()));
                    for i in below..local_rows {
                        let priority = if i == below {
                            Priority::High
                        } else {
                            Priority::Normal
                        };
                        let x = &b_tiles[i + j * local_rows];
                        update2(f, priority, &panel[i - row_k], x, sum, add_adjoint_product);
                    }
                }
                if nr != 1 {
                    for sum in &workspace.sum {
                        reduce(f, &pipelines, kr as i32, r == kr, sum);
                    }
                }
            }

            if r == kr {
                let diagonal = &panel[0];
                for (j, sum) in workspace.sum.iter().enumerate() {
                    let target = &b_tiles[row_k + j * local_rows];
                    if update {
                        update2(f, Priority::High, diagonal, sum, target, subtract_and_solve);
                    } else {
                        update1(f, Priority::High, diagonal, target, solve);
                    }
                }
            }
        }
    })
}

/// `sum += l^H x`.
fn add_adjoint_product<T: ComplexField>(l: MatRef<'_, T>, x: MatRef<'_, T>, sum: MatMut<'_, T>) {
    matmul(sum, Accum::Add, l.adjoint(), x, T::one_impl(), Par::Seq);
}

/// `b = l^-H b`, reading the lower triangle of `l`.
fn solve<T: ComplexField>(l: MatRef<'_, T>, b: MatMut<'_, T>) {
    solve_upper_triangular_in_place(l.adjoint(), b, Par::Seq);
}

/// `b = l^-H (b - sum)`.
fn subtract_and_solve<T: ComplexField>(l: MatRef<'_, T>, sum: MatRef<'_, T>, mut b: MatMut<'_, T>) {
    b -= sum;
    solve(l, b);
}

/// Sum a tile over its process column, onto `root`.
pub(crate) fn reduce<'env, T: Scalar + Send + Sync + 'env>(
    f: &mut Flow<'_, 'env>,
    pipelines: &Pipelines<'env>,
    root: i32,
    is_root: bool,
    tile: &Handle<'env, T>,
) {
    let (input, output) = (tile.clone(), tile.clone());
    f.comm(
        &pipelines.col[0],
        Use::Exclusive,
        &[tile.write()],
        move |comm, ctx| {
            let tile = ctx.read(&input);
            let tile = tile.try_read().expect("unlocked tile");
            let mut packed = Vec::with_capacity(tile.nrows() * tile.ncols());
            for j in 0..tile.ncols() {
                for i in 0..tile.nrows() {
                    packed.push(tile[(i, j)]);
                }
            }
            comm.reduce(root, SystemOperation::sum(), packed)
        },
        move |request, ctx| {
            if is_root {
                let packed = request.into_buffer();
                let tile = ctx.write(&output);
                let mut tile = tile.try_write().expect("unlocked tile");
                let rows = tile.nrows();
                for j in 0..tile.ncols() {
                    for i in 0..rows {
                        tile[(i, j)] = packed[j * rows + i];
                    }
                }
            }
        },
    );
}
