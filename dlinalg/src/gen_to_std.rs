// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/gen_to_std/impl.h (distributed lower
// triangle, `call_L`) in DLA-Future at 09fe442.

use colmat::{
    Accum, Mat, MatMut, MatRef, Par,
    linalg::{
        matmul::{
            matmul,
            triangular::{self, BlockStructure},
        },
        triangular_solve::solve_lower_triangular_in_place,
    },
    traits::ComplexField,
};
use dlinalg_flow::{Options, Priority, Stats, run};
use threadteam::Exec;

use crate::{
    MatrixMut, PanelAxis, broadcast_panel, broadcast_panel_transposed,
    mpi::{Grid, Scalar},
    tile_tasks::{
        Buffer, Handle, assert_aligned, assert_on_grid, assert_square, local_sizes, update1,
        update2, workspace_slots,
    },
};

/// Receive tiles of one step, named after what they hold at step `k`.
struct Workspace<B> {
    /// Block column `k` of `L`, along the local rows.
    l: Vec<B>,
    /// The same, along the local columns.
    l_mirror: Vec<B>,
    /// Block row `k` of `A` left of the diagonal, along the local columns.
    a_row: Vec<B>,
    /// The diagonal tile of `A`.
    a_diagonal: B,
    /// Block column `k` of `A`, along the local rows.
    a: Vec<B>,
    /// The same, along the local columns.
    a_mirror: Vec<B>,
}

/// Overwrite the lower triangle of the Hermitian `matrix_a` with that of
/// `L^-1 A L^-H`, the standard form of the generalized eigenproblem, where `L`
/// is the lower triangle of `matrix_l`, for example from a Cholesky
/// factorization of `B`. Only the lower triangles are read, the strict upper
/// triangle of `matrix_a` is not written, and `matrix_l` is not modified.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if the matrices are not square with tiles meeting on the diagonal,
/// not aligned with each other, or not distributed over `grid`.
pub fn gen_to_std<T: Scalar + ComplexField + Send + Sync>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix_a: &mut MatrixMut<'_, T>,
    matrix_l: &mut MatrixMut<'_, T>,
) -> Stats {
    let dist = matrix_a.distribution();
    let (rows, cols) = (dist.rows, dist.cols);
    assert_square(rows, cols);
    assert_aligned(rows, matrix_l.distribution().rows);
    assert_aligned(cols, matrix_l.distribution().cols);
    assert_on_grid(rows, cols, grid);
    assert_on_grid(
        matrix_l.distribution().rows,
        matrix_l.distribution().cols,
        grid,
    );

    let (widths, slots) = workspace_slots(rows);
    let row_sizes = local_sizes(rows);
    let col_sizes = local_sizes(cols);
    let mut workspaces: Vec<Workspace<Buffer<T>>> = widths
        .iter()
        .map(|&w| {
            let tall = |sizes: &[usize]| sizes.iter().map(|&h| Buffer::new(h, w)).collect();
            Workspace {
                l: tall(&row_sizes),
                l_mirror: tall(&col_sizes),
                a_row: col_sizes.iter().map(|&n| Buffer::new(w, n)).collect(),
                a_diagonal: Buffer::new(w, w),
                a: tall(&row_sizes),
                a_mirror: tall(&col_sizes),
            }
        })
        .collect();

    let options = grid.flow_options(options);
    let workspaces = &mut workspaces;
    let n = rows.len();
    // Reborrowing views, because `into_tiles` consumes them.
    let a_tiles = matrix_a.submatrix_mut(0..n, 0..n).into_tiles();
    let l_tiles = matrix_l.submatrix_mut(0..n, 0..n).into_tiles();
    run(exec, options, move |f| {
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let a_tiles: Vec<_> = a_tiles.into_iter().map(|t| f.register(t)).collect();
        let l_tiles: Vec<_> = l_tiles.into_iter().map(|t| f.register(t)).collect();
        let workspaces: Vec<Workspace<Handle<'_, T>>> = workspaces
            .iter_mut()
            .map(|w| Workspace {
                l: w.l.iter_mut().map(|x| x.register(f)).collect(),
                l_mirror: w.l_mirror.iter_mut().map(|x| x.register(f)).collect(),
                a_row: w.a_row.iter_mut().map(|x| x.register(f)).collect(),
                a_diagonal: w.a_diagonal.register(f),
                a: w.a.iter_mut().map(|x| x.register(f)).collect(),
                a_mirror: w.a_mirror.iter_mut().map(|x| x.register(f)).collect(),
            })
            .collect();

        let (r, c) = grid.coords();
        let (r, c) = (r as usize, c as usize);
        let nt = rows.tiles();
        let (local_rows, local_cols) = (rows.local_tiles(), cols.local_tiles());
        let at = |i: usize, j: usize| i + j * local_rows;

        for k in 0..nt {
            let kr = rows.tile_owner(k).expect("tile owner");
            let kc = cols.tile_owner(k).expect("tile owner");
            let workspace = &workspaces[slots[k]];
            // First local tile row and column at k and after k.
            let (row_k, col_k) = (rows.local_tile_prefix(k), cols.local_tile_prefix(k));
            let (below, right) = (rows.local_tile_prefix(k + 1), cols.local_tile_prefix(k + 1));
            let tail = |first: usize| rows.tile_range(first).expect("tile in range").start..n;

            // Block column k of L, to all rows and columns that need it.
            let l_panel: Vec<_> = (row_k..local_rows)
                .map(|i| {
                    if kc == c {
                        l_tiles[at(i, col_k)].clone()
                    } else {
                        workspace.l[i].clone()
                    }
                })
                .collect();
            let l_mirrored: Vec<_> = (col_k..local_cols)
                .map(|j| {
                    let global = cols.global_tile(j).expect("local column tile");
                    rows.local_tile(global)
                        .is_none()
                        .then(|| workspace.l_mirror[j].clone())
                })
                .collect();
            broadcast_panel_transposed(
                f,
                &pipelines,
                0,
                PanelAxis::Column,
                kc as i32,
                c as i32,
                rows.subaxis(tail(k)),
                cols.subaxis(tail(k)),
                &l_panel,
                &l_mirrored,
            );

            // The final triangular solve of the reduction is reordered to use
            // L only once: step k applies it to all earlier block columns.
            if r == kr {
                let diagonal = &l_panel[0];
                for j in 0..col_k {
                    update1(
                        f,
                        Priority::High,
                        diagonal,
                        &a_tiles[at(row_k, j)],
                        solve_left,
                    );
                }
            }
            if k + 1 < nt {
                let a_row: Vec<_> = (0..col_k)
                    .map(|j| {
                        if r == kr {
                            a_tiles[at(row_k, j)].clone()
                        } else {
                            workspace.a_row[j].clone()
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
                    &a_row,
                );
                for (j, x) in a_row.iter().enumerate() {
                    for i in below..local_rows {
                        let target = &a_tiles[at(i, j)];
                        let l = &l_panel[i - row_k];
                        update2(f, Priority::Normal, l, x, target, subtract_product);
                    }
                }
            }

            // Reduce the diagonal tile.
            if (r, c) == (kr, kc) {
                let target = &a_tiles[at(row_k, col_k)];
                update1(f, Priority::High, &l_panel[0], target, reduce_diagonal);
            }
            if k + 1 == nt {
                break;
            }

            // First half of the panel update. The reduced diagonal tile of A
            // goes down its process column.
            let diagonal = (c == kc).then(|| {
                let a_diagonal = if r == kr {
                    a_tiles[at(row_k, col_k)].clone()
                } else {
                    workspace.a_diagonal.clone()
                };
                broadcast_panel(
                    f,
                    &pipelines,
                    0,
                    PanelAxis::Row,
                    kr as i32,
                    r as i32,
                    std::slice::from_ref(&a_diagonal),
                );
                let l_diagonal = match &l_mirrored[0] {
                    Some(tile) => tile,
                    None => &l_panel[0],
                };
                for i in below..local_rows {
                    let target = &a_tiles[at(i, col_k)];
                    update1(f, Priority::High, l_diagonal, target, solve_right_adjoint);
                    let l = &l_panel[i - row_k];
                    update2(
                        f,
                        Priority::High,
                        l,
                        &a_diagonal,
                        target,
                        subtract_half_hemm,
                    );
                }
                a_diagonal
            });

            // Block column k of A, to all rows and columns that need it.
            let a_panel: Vec<_> = (below..local_rows)
                .map(|i| {
                    if kc == c {
                        a_tiles[at(i, col_k)].clone()
                    } else {
                        workspace.a[i].clone()
                    }
                })
                .collect();
            let a_mirrored: Vec<_> = (right..local_cols)
                .map(|j| {
                    let global = cols.global_tile(j).expect("local column tile");
                    rows.local_tile(global)
                        .is_none()
                        .then(|| workspace.a_mirror[j].clone())
                })
                .collect();
            broadcast_panel_transposed(
                f,
                &pipelines,
                0,
                PanelAxis::Column,
                kc as i32,
                c as i32,
                rows.subaxis(tail(k + 1)),
                cols.subaxis(tail(k + 1)),
                &a_panel,
                &a_mirrored,
            );

            // Rank-2k update of the trailing matrix.
            for j in right..local_cols {
                let global = cols.global_tile(j).expect("local column tile");
                // Look-ahead: the next panel is updated first.
                let priority = if global == k + 1 {
                    Priority::High
                } else {
                    Priority::Normal
                };
                // Tile `global` of the two panels, seen from this column.
                let l_right = match &l_mirrored[j - col_k] {
                    Some(tile) => tile,
                    None => &l_panel[rows.local_tile_prefix(global) - row_k],
                };
                let a_right = match &a_mirrored[j - right] {
                    Some(tile) => tile,
                    None => &a_panel[rows.local_tile_prefix(global) - below],
                };
                if let Some(i) = rows.local_tile(global) {
                    let (a, l) = (&a_panel[i - below], &l_panel[i - row_k]);
                    update2(f, priority, a, l, &a_tiles[at(i, j)], subtract_her2k);
                }
                for g in global + 1..nt {
                    if let Some(i) = rows.local_tile(g) {
                        let (a, l) = (&a_panel[i - below], &l_panel[i - row_k]);
                        let target = &a_tiles[at(i, j)];
                        update2(
                            f,
                            Priority::Normal,
                            a,
                            l_right,
                            target,
                            subtract_adjoint_product,
                        );
                        update2(
                            f,
                            Priority::Normal,
                            l,
                            a_right,
                            target,
                            subtract_adjoint_product,
                        );
                    }
                }
            }

            // Second half of the panel update.
            if let Some(a_diagonal) = &diagonal {
                for i in below..local_rows {
                    let target = &a_tiles[at(i, col_k)];
                    let l = &l_panel[i - row_k];
                    update2(f, Priority::High, l, a_diagonal, target, subtract_half_hemm);
                }
            }
        }
    })
}

/// The tile kernel of `hegst`: overwrite the lower triangle of the Hermitian
/// `a` with that of `l^-1 a l^-H`, reading only the lower triangles.
///
/// Two triangular solves on the full tile, until colmat releases the kernel of
/// tensor4all/colmat-rs#462; replace the body with it then.
fn reduce_diagonal<T: ComplexField>(l: MatRef<'_, T>, mut a: MatMut<'_, T>) {
    let n = a.nrows();
    let mut full = Mat::from_fn(n, n, |i, j| {
        if i > j {
            a[(i, j)].clone()
        } else if i < j {
            T::conj_impl(&a[(j, i)])
        } else {
            real(&a[(i, i)])
        }
    });
    solve_left(l, full.as_mut());
    solve_right_adjoint(l, full.as_mut());
    for j in 0..n {
        a[(j, j)] = real(&full[(j, j)]);
        for i in j + 1..n {
            a[(i, j)] = full[(i, j)].clone();
        }
    }
}

fn real<T: ComplexField>(x: &T) -> T {
    T::from_real_impl(&T::real_part_impl(x))
}

/// `b = l^-1 b`.
fn solve_left<T: ComplexField>(l: MatRef<'_, T>, b: MatMut<'_, T>) {
    solve_lower_triangular_in_place(l, b, Par::Seq);
}

/// `b = b l^-H`, solved as `conj(l) x^T = b^T`.
fn solve_right_adjoint<T: ComplexField>(l: MatRef<'_, T>, b: MatMut<'_, T>) {
    solve_lower_triangular_in_place(l.conjugate(), b.transpose_mut(), Par::Seq);
}

/// `c -= a b`.
fn subtract_product<T: ComplexField>(a: MatRef<'_, T>, b: MatRef<'_, T>, c: MatMut<'_, T>) {
    matmul(c, Accum::Add, a, b, minus(1.0), Par::Seq);
}

/// `c -= a b^H`.
fn subtract_adjoint_product<T: ComplexField>(a: MatRef<'_, T>, b: MatRef<'_, T>, c: MatMut<'_, T>) {
    matmul(c, Accum::Add, a, b.adjoint(), minus(1.0), Par::Seq);
}

fn minus<T: ComplexField>(x: f64) -> T {
    T::from_f64_impl(-x)
}

/// `b -= l h / 2`, with `h` Hermitian and given by its lower triangle. The
/// diagonal of `h` is real, as `reduce_diagonal` leaves it.
fn subtract_half_hemm<T: ComplexField>(l: MatRef<'_, T>, h: MatRef<'_, T>, mut b: MatMut<'_, T>) {
    use BlockStructure::{Rectangular, StrictTriangularUpper, TriangularLower};
    let half = minus::<T>(0.5);
    triangular::matmul(
        b.as_mut(),
        Rectangular,
        Accum::Add,
        l,
        Rectangular,
        h,
        TriangularLower,
        half.clone(),
        Par::Seq,
    );
    triangular::matmul(
        b,
        Rectangular,
        Accum::Add,
        l,
        Rectangular,
        h.adjoint(),
        StrictTriangularUpper,
        half,
        Par::Seq,
    );
}

/// The lower triangle of `c -= a b^H + b a^H`, with a real diagonal.
fn subtract_her2k<T: ComplexField>(a: MatRef<'_, T>, b: MatRef<'_, T>, mut c: MatMut<'_, T>) {
    for (x, y) in [(a, b), (b, a)] {
        triangular::matmul(
            c.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Add,
            x,
            BlockStructure::Rectangular,
            y.adjoint(),
            BlockStructure::Rectangular,
            minus::<T>(1.0),
            Par::Seq,
        );
    }
    for i in 0..c.nrows() {
        c[(i, i)] = real(&c[(i, i)]);
    }
}
