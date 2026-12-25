// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/bt_reduction_to_band/impl.h
// (distributed CPU path) in DLA-Future at 09fe442.
//! Back transformation of the reduction to band form.

use colmat::{Accum, MatMut, MatRef, Par, linalg::matmul::matmul};
use dlinalg_flow::{Flow, Options, Priority, Stats, Use, run};
use mpi::collective::SystemOperation;
use threadteam::Exec;

use crate::{
    BandScalar, MatrixMut,
    band_reduction::{Buffer, Sub, broadcast, subs},
    mpi::Grid,
    t_factor::t_factor,
    tile_tasks::{Handle, assert_aligned, assert_on_grid, assert_square},
};

/// Steps in flight. A step reuses the buffers of the step two before it, which
/// bounds the memory.
const WORKSPACES: usize = 2;

/// Buffers of one step. Panels are indexed by local tile of the whole axis.
struct Workspace<T> {
    v: Vec<Buffer<T>>,
    /// `V T^H`.
    w: Vec<Buffer<T>>,
    t: Buffer<T>,
    /// `W^H C`, along the local columns of `C`.
    w2: Vec<Buffer<T>>,
}

/// Overwrite `matrix_c` with `Q C`, where `Q` is the orthogonal (unitary) factor
/// of [`reduction_to_band`](crate::reduction_to_band), given by its outputs:
/// the reflectors stored in `matrix_v` and their scalar factors `taus`. If the
/// columns of `C` are eigenvectors of the band matrix, those of `Q C` are
/// eigenvectors of the reduced matrix.
///
/// `matrix_c` may have any number of columns, distributed in any way. To
/// transform only some columns, for a partial spectrum, pass them as a
/// [submatrix](MatrixMut::submatrix_mut); the other columns are not accessed.
/// Only the reflectors in `matrix_v` are read.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. The results are bitwise equal for any
/// number of workers on the same process grid, given an MPI library whose
/// reductions are repeatable. MPI errors end the job, as configured by
/// [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if `matrix_v` is not square, its row and column tiles differ in size
/// or do not start on a tile boundary, `band` is zero or does not divide the
/// tile size, the rows of the two matrices are not aligned, either matrix is not
/// distributed over `grid`, or `taus` does not have the shape returned by
/// `reduction_to_band` for this matrix and band width.
pub fn bt_reduction_to_band<T: BandScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    band: usize,
    matrix_c: &mut MatrixMut<'_, T>,
    matrix_v: &MatrixMut<'_, T>,
    taus: &[Vec<T>],
) -> Stats {
    let dist_v = matrix_v.distribution();
    let dist_c = matrix_c.distribution();
    let rows = dist_v.rows;
    assert_square(rows, dist_v.cols);
    assert_aligned(rows, dist_c.rows);
    assert_on_grid(rows, dist_v.cols, grid);
    assert_on_grid(dist_c.rows, dist_c.cols, grid);
    let (nb, row_ranks, r, offset) = rows.layout();
    let (_, col_ranks, c, _) = dist_v.cols.layout();
    assert_eq!(offset, 0, "matrix must start on a tile boundary");
    assert!(
        band > 0 && nb % band == 0,
        "band width must divide the tile size"
    );

    let n = rows.len();
    // A reflector of size one is not needed, also for complex scalars.
    let reflectors = n.saturating_sub(band.saturating_add(1));
    let panels = reflectors.div_ceil(band);
    let width_of = |panel: usize| band.min(reflectors - panel * band);
    let owner_of = |panel: usize| {
        let column = dist_v.cols.element_owner(panel * band);
        column.expect("panel in range")
    };
    assert!(
        taus.len() == panels
            && (0..panels).all(|p| owner_of(p) != c || taus[p].len() == width_of(p)),
        "scalar factors do not belong to this matrix and band width"
    );

    // As in the reduction, so that a gang does not wait for all earlier tasks.
    let gang_width = exec.budget().get().saturating_sub(1).div_ceil(2).max(1);
    let options = grid.flow_options(options);
    let v_local = matrix_v.local();
    let (local_rows, local_cols) = (rows.local_tiles(), dist_c.cols.local_tiles());
    // A reborrowing view, because `into_tiles` consumes it.
    let c_tiles = matrix_c
        .submatrix_mut(0..n, 0..dist_c.cols.len())
        .into_tiles();
    run(exec, options, move |f| {
        if panels == 0 || dist_c.cols.is_empty() {
            return;
        }
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let (row, col) = (&pipelines.row[0], &pipelines.col[0]);
        let c_tiles: Vec<Handle<'_, T>> = c_tiles.into_iter().map(|t| f.register(t)).collect();
        let workspaces: Vec<Workspace<T>> = (0..WORKSPACES)
            .map(|_| Workspace {
                v: buffers(f, local_rows),
                w: buffers(f, local_rows),
                t: f.register(Vec::new()),
                w2: buffers(f, local_cols),
            })
            .collect();

        // Q = Q_0 Q_1 ... with Q_p = I - V T V^H, so the last panel comes first.
        for panel in (0..panels).rev() {
            let k = width_of(panel);
            let start = (panel + 1) * band;
            let panel_col = owner_of(panel);
            let is_root = c == panel_col;
            let Workspace { v, w, t, w2 } = &workspaces[panel % WORKSPACES];
            let row_subs = subs(rows, r, nb, start);

            if is_root {
                let has_head = rows.element_owner(start) == Some(r);
                let first_col = dist_v.cols.local_element_prefix(panel * band);
                for (i, s) in row_subs.iter().enumerate() {
                    let tile = rows.tile_range(s.global).expect("tile in range");
                    let first_row = rows.local_element_prefix(tile.start + s.offset);
                    let source = v_local.submatrix(first_row, first_col, s.len, k);
                    copy_reflectors(f, source, &v[s.local], has_head && i == 0);
                }
                let taus = f.register(&taus[panel]);
                let tiles = row_subs
                    .iter()
                    .map(|s| (v[s.local].clone(), s.len))
                    .collect();
                t_factor(f, col, row_ranks, tiles, &taus, k, t, gang_width);
                for s in &row_subs {
                    multiply_t(f, &v[s.local], t, &w[s.local], s.len, k);
                }
            }

            if col_ranks > 1 {
                for s in &row_subs {
                    broadcast(f, row, panel_col, is_root, &w[s.local], s.len * k);
                }
            }

            // W2 = W^H C, summed over the process column.
            for (j, w2) in w2.iter().enumerate() {
                clear(f, w2);
                for s in &row_subs {
                    project(
                        f,
                        &w[s.local],
                        &c_tiles[s.local + j * local_rows],
                        w2,
                        *s,
                        k,
                    );
                }
                if row_ranks > 1 {
                    let global = dist_c.cols.global_tile(j).expect("local tile");
                    let cols = dist_c.cols.tile_range(global).expect("tile in range");
                    all_reduce(f, col, w2, k * cols.len());
                }
            }

            if col_ranks > 1 {
                for s in &row_subs {
                    broadcast(f, row, panel_col, is_root, &v[s.local], s.len * k);
                }
            }

            // C = C - V W2.
            for (j, w2) in w2.iter().enumerate() {
                for s in &row_subs {
                    subtract(
                        f,
                        &v[s.local],
                        w2,
                        &c_tiles[s.local + j * local_rows],
                        *s,
                        k,
                    );
                }
            }
        }
    })
}

fn buffers<'env, T: BandScalar>(f: &mut Flow<'_, 'env>, count: usize) -> Vec<Buffer<T>> {
    (0..count).map(|_| f.register(Vec::new())).collect()
}

/// Copy the reflectors of one panel tile, made well formed in the head tile.
fn copy_reflectors<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    source: MatRef<'env, T>,
    v: &Buffer<T>,
    head: bool,
) {
    let output = v.clone();
    f.task(Priority::High, &[v.write()], move |ctx| {
        let mut out = ctx.write(&output);
        out.clear();
        out.reserve(source.nrows() * source.ncols());
        for j in 0..source.ncols() {
            for i in 0..source.nrows() {
                out.push(match (head, i.cmp(&j)) {
                    (true, std::cmp::Ordering::Less) => T::ZERO,
                    (true, std::cmp::Ordering::Equal) => T::ONE,
                    _ => source[(i, j)],
                });
            }
        }
    });
}

/// `W = V T^H` for a tile of `m` rows.
fn multiply_t<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    v: &Buffer<T>,
    t: &Buffer<T>,
    w: &Buffer<T>,
    m: usize,
    k: usize,
) {
    let (v_in, t_in, out) = (v.clone(), t.clone(), w.clone());
    f.task(
        Priority::High,
        &[v.read(), t.read(), w.write()],
        move |ctx| {
            let mut out = ctx.write(&out);
            out.clear();
            out.resize(m * k, T::ZERO);
            matmul(
                MatMut::from_column_major_slice_mut(&mut out, m, k),
                Accum::Add,
                MatRef::from_column_major_slice(&ctx.read(&v_in), m, k),
                MatRef::from_column_major_slice(&ctx.read(&t_in), k, k).adjoint(),
                T::ONE,
                Par::Seq,
            );
        },
    );
}

/// Empty a buffer, which then counts as zero.
fn clear<'env, T: BandScalar>(f: &mut Flow<'_, 'env>, data: &Buffer<T>) {
    let output = data.clone();
    f.task(Priority::High, &[data.write()], move |ctx| {
        ctx.write(&output).clear();
    });
}

/// `W2 += W^H C` for the part `sub` of a tile of `C`.
fn project<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    w: &Buffer<T>,
    c: &Handle<'env, T>,
    w2: &Buffer<T>,
    sub: Sub,
    k: usize,
) {
    let (w_in, c_in, out) = (w.clone(), c.clone(), w2.clone());
    f.task(
        Priority::Normal,
        &[w.read(), c.read(), w2.write()],
        move |ctx| {
            let tile = ctx.read(&c_in);
            let tile = tile.try_read().expect("unlocked tile");
            let cols = tile.ncols();
            let mut out = ctx.write(&out);
            out.resize(k * cols, T::ZERO);
            matmul(
                MatMut::from_column_major_slice_mut(&mut out, k, cols),
                Accum::Add,
                MatRef::from_column_major_slice(&ctx.read(&w_in), sub.len, k).adjoint(),
                tile.as_ref().submatrix(sub.offset, 0, sub.len, cols),
                T::ONE,
                Par::Seq,
            );
        },
    );
}

/// `C -= V W2` for the part `sub` of a tile of `C`.
fn subtract<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    v: &Buffer<T>,
    w2: &Buffer<T>,
    c: &Handle<'env, T>,
    sub: Sub,
    k: usize,
) {
    let (v_in, w2_in, out) = (v.clone(), w2.clone(), c.clone());
    f.task(
        Priority::Normal,
        &[v.read(), w2.read(), c.write()],
        move |ctx| {
            let mut tile = ctx.write(&out);
            let tile = tile.get_mut().expect("unpoisoned tile");
            let cols = tile.ncols();
            matmul(
                tile.as_mut().submatrix_mut(sub.offset, 0, sub.len, cols),
                Accum::Add,
                MatRef::from_column_major_slice(&ctx.read(&v_in), sub.len, k),
                MatRef::from_column_major_slice(&ctx.read(&w2_in), k, cols),
                T::MINUS_ONE,
                Par::Seq,
            );
        },
    );
}

/// Sum `data` of `len` elements over all ranks. An empty buffer counts as zero.
fn all_reduce<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    chain: &dlinalg_flow::Chain<crate::mpi::Communicator<'env>>,
    data: &Buffer<T>,
    len: usize,
) {
    let (input, output) = (data.clone(), data.clone());
    f.comm(
        chain,
        Use::Exclusive,
        &[data.write()],
        move |comm, ctx| {
            let mut buffer = ctx.read(&input).clone();
            buffer.resize(len, T::ZERO);
            comm.all_reduce(SystemOperation::sum(), buffer)
        },
        move |request, ctx| *ctx.write(&output) = request.into_buffer(),
    );
}
