// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/bt_band_to_tridiag/impl.h (local and
// distributed CPU paths) in DLA-Future at 09fe442.
//! Back transformation of the reduction from band to tridiagonal form.
//!
//! The reflectors of `band` successive sweeps with the same step form a block:
//! stored as a rectangle, but applied as the parallelogram `V`, each one a row
//! below the one before.
//!
//! ```text
//! stored     V            rows of E, in tiles of `band` rows
//!                         X  not changed
//! t t t t    1 0 0 0      X
//! a b c d    a 1 0 0      X
//! a b c d    a b 1 0      X
//! a b c d    a b c 1      Y
//!            0 b c d      Y
//!            0 0 c d      Y
//!            0 0 0 d      Y
//! ```
//!
//! A block therefore changes at most two tiles, which may belong to two ranks.

mod kernels;
#[cfg(test)]
mod tests;

use dlinalg_flow::{Chain, Data, Flow, Options, Priority, Stats, run};
use threadteam::Exec;

use crate::{
    Axis, Matrix, MatrixMut, TridiagScalar,
    band_reduction::{Buffer, broadcast},
    band_to_tridiag::{TagBook, TagCounter, receive, send, steps, sweeps},
    mpi::{Communicator, Grid},
    tile_tasks::{Handle, assert_aligned, assert_on_grid, assert_square},
};

use kernels::{Factors, Part, apply, project, subtract};

/// Reflectors applied together within one rank, as in DLA-Future
/// (`bt_band_to_tridiag_hh_apply_group_size`). Across ranks a whole block is
/// applied at once, for fewer messages.
const GROUP: usize = 64;

/// A block of reflectors: step `step` of the sweeps from `group * band` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    group: usize,
    step: usize,
    /// Number of reflectors.
    k: usize,
}

impl Block {
    /// The tile of `band` rows which stores the block, and holds the row above
    /// the first one it changes.
    fn tile(self) -> usize {
        self.group + self.step
    }
}

/// The blocks in order of application, with their epochs.
///
/// A block must follow those to its right and above it, seen as a matrix of
/// steps (rows from the diagonal) by groups. As in DLA-Future they are ordered
/// by epochs, whose blocks change disjoint rows:
///
/// ```text
/// 5
/// 6 4
/// 7 5 3
/// 8 6 4 2
/// 9 7 5 3 1
/// ```
fn blocks(n: usize, band: usize, complex: bool) -> Vec<(usize, Block)> {
    let mut probes = 0;
    blocks_with_probes(n, band, complex, &mut probes)
}

/// The blocks, counting the candidate blocks examined in the epoch scan.
fn blocks_with_probes(
    n: usize,
    band: usize,
    complex: bool,
    probes: &mut usize,
) -> Vec<(usize, Block)> {
    let sweeps = sweeps(n, complex);
    if sweeps == 0 {
        return Vec::new();
    }
    let groups = sweeps.div_ceil(band);
    let max_steps = steps(n, band, 0);
    let mut blocks = Vec::new();
    for epoch in 0..groups + max_steps - 1 {
        // Along an epoch, group - step is constant.
        let first_group = (groups - 1).saturating_sub(epoch);
        let first_step = epoch.saturating_sub(groups - 1);
        for (group, step) in (first_group..groups).zip(first_step..) {
            *probes += 1;
            let first = group * band;
            // The number of steps does not increase from sweep to sweep.
            let k = (first..sweeps.min(first + band))
                .take_while(|&sweep| step < steps(n, band, sweep))
                .count();
            // Once a block is empty, so is every later one in this epoch.
            if k == 0 {
                break;
            }
            blocks.push((epoch, Block { group, step, k }));
        }
    }
    blocks
}

/// The tiles of `band` rows changed by a block, with the rows of `V` they take:
/// `(tile, first row in the tile, first row of V, rows)`.
fn parts(n: usize, band: usize, block: Block) -> Vec<(usize, Part)> {
    let start = block.tile() * band + 1;
    let rows = (block.k + band - 1).min(n - start);
    let top = rows.min(band - 1);
    [
        (
            block.tile(),
            Part {
                offset: 1,
                first: 0,
                rows: top,
            },
        ),
        (
            block.tile() + 1,
            Part {
                offset: 0,
                first: top,
                rows: rows - top,
            },
        ),
    ]
    .into_iter()
    .filter(|(_, part)| part.rows > 0)
    .collect()
}

/// Buffers of one block, reused by a later one.
struct Slot<T> {
    /// The block as stored: `band` rows, the scalar factors in the first one.
    stored: Buffer<T>,
    factors: Data<Factors<T>>,
    /// `V^H E` for a block split between two ranks, along the local columns of
    /// `E`: the parts of this rank and of the other one.
    projections: Vec<[Buffer<T>; 2]>,
}

/// Overwrite `matrix_e` with `Q E`, where `Q` is the orthogonal (unitary) factor
/// of [`band_to_tridiagonal`](crate::band_to_tridiagonal), given by the
/// [`reflectors`](crate::Tridiagonal::reflectors) it returned for the same
/// `band`. If the columns of `E` are eigenvectors of the tridiagonal matrix,
/// those of `Q E` are eigenvectors of the band matrix.
///
/// `matrix_e` may have any number of columns, distributed in any way. To
/// transform only some columns, for a partial spectrum, pass them as a
/// [submatrix](MatrixMut::submatrix_mut); the other columns are not accessed.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. The results are bitwise equal for any
/// number of workers on the same process grid. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Panics
/// Panics if `reflectors` is not square, its row and column tiles differ in size
/// or do not start on a tile boundary, `band` is zero or does not divide the
/// tile size, the rows of the two matrices do not have the same tiles on the
/// same ranks, or either matrix is not distributed over `grid`.
pub fn bt_band_to_tridiagonal<T: TridiagScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    band: usize,
    matrix_e: &mut MatrixMut<'_, T>,
    reflectors: &Matrix<T>,
) -> Stats {
    back_transform(exec, options, grid, band, GROUP, matrix_e, reflectors)
}

fn back_transform<T: TridiagScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    band: usize,
    apply_group: usize,
    matrix_e: &mut MatrixMut<'_, T>,
    reflectors: &Matrix<T>,
) -> Stats {
    let dist_v = reflectors.distribution();
    let dist_e = matrix_e.distribution();
    assert_square(dist_v.rows, dist_v.cols);
    assert_aligned(dist_v.rows, dist_e.rows);
    assert_on_grid(dist_v.rows, dist_v.cols, grid);
    assert_on_grid(dist_e.rows, dist_e.cols, grid);
    let (nb, _, r, offset) = dist_v.rows.layout();
    let (_, col_ranks, c, _) = dist_v.cols.layout();
    let (nb_e, _, _, offset_e) = dist_e.rows.layout();
    // Also for a matrix within one tile, which is aligned in any case.
    assert_eq!(nb, nb_e, "matrices need the same row tiles");
    assert_eq!(
        (offset, offset_e),
        (0, 0),
        "matrices must start on a tile boundary"
    );
    assert!(
        band > 0 && nb % band == 0,
        "band width must divide the tile size"
    );
    let tags = match TagCounter::new(grid.tag_upper_bound()) {
        Ok(tags) => tags,
        // The bound is the same on every rank.
        Err(error) => panic!("{error}"),
    };

    let n = dist_v.rows.len();
    let rows = dist_e.rows.retiled(band);
    let owner = |tile: usize| rows.tile_owner(tile).expect("tile in range");
    let local_cols = dist_e.cols.local_tiles();
    // The blocks this rank takes part in: it is in the process row which stores
    // them, or in the one which holds the lower tile.
    let mine: Vec<(usize, Block)> = blocks(n, band, T::COMPLEX)
        .into_iter()
        .filter(|&(_, block)| {
            owner(block.tile()) == r
                || local_cols > 0 && parts(n, band, block).iter().any(|&(t, _)| owner(t) == r)
        })
        .collect();
    // Two epochs in flight: this bounds the memory for reflectors.
    let slots = 2 * mine
        .chunk_by(|a, b| a.0 == b.0)
        .map(<[_]>::len)
        .max()
        .unwrap_or(0);

    let options = grid.flow_options(options);
    let local = reflectors.local();
    // A reborrowing view, because `into_tiles` consumes it.
    let e_tiles = matrix_e
        .submatrix_mut(0..n, 0..dist_e.cols.len())
        .with_row_tiles(band)
        .into_tiles();
    run(exec, options, move |f| {
        if n == 0 || dist_e.cols.is_empty() {
            return;
        }
        let pipelines = match grid.pipelines(f, 1) {
            Ok(pipelines) => pipelines,
            Err(error) => panic!("{error}"),
        };
        let (row, col) = (&pipelines.row[0], &pipelines.col[0]);
        let mut tags = TagBook::new(tags);
        let e_tiles: Vec<Handle<'_, T>> = e_tiles.into_iter().map(|t| f.register(t)).collect();
        let slots: Vec<Slot<T>> = (0..slots)
            .map(|_| Slot {
                stored: f.register(Vec::new()),
                factors: f.register(Factors::default()),
                projections: (0..local_cols)
                    .map(|_| [f.register(Vec::new()), f.register(Vec::new())])
                    .collect(),
            })
            .collect();

        for (&(_, block), slot) in mine.iter().zip(slots.iter().cycle()) {
            let Block { group, k, .. } = block;
            let Slot {
                stored,
                factors,
                projections,
            } = slot;
            let parts = parts(n, band, block);
            let len = band * k;
            let home = owner(block.tile());

            // The reflectors to the ranks which hold a tile to be changed.
            if r == home {
                let first = group * band;
                let root = dist_v.cols.element_owner(first).expect("column in range");
                if c == root {
                    let first_row = block.tile() * band;
                    let height = band.min(n - first_row);
                    let source = local.submatrix(
                        dist_v.rows.local_element_prefix(first_row),
                        dist_v.cols.local_element_prefix(first),
                        height,
                        k,
                    );
                    let output = stored.clone();
                    f.task(Priority::High, &[stored.write()], move |ctx| {
                        let mut out = ctx.write(&output);
                        out.clear();
                        out.resize(len, T::ZERO);
                        for (j, column) in out.chunks_exact_mut(band).enumerate() {
                            for (i, x) in column[..height].iter_mut().enumerate() {
                                *x = source[(i, j)];
                            }
                        }
                    });
                }
                if col_ranks > 1 {
                    broadcast(f, row, root, c == root, stored, len);
                }
            }
            if local_cols == 0 {
                continue;
            }
            if let Some(peer) = parts.iter().map(|&(t, _)| owner(t)).find(|&p| p != home) {
                if r == home {
                    let (tag, token) = tags.next_send(f, r, peer);
                    send(f, col, peer, tag, stored, &[&token], Clone::clone);
                } else {
                    let (tag, token) = tags.next_recv(f, home, r);
                    receive(f, col, home, tag, len, stored, &[&token], |data, out| {
                        *out = data;
                    });
                }
            }

            let held: Vec<(usize, Part)> = parts
                .iter()
                .copied()
                .filter(|&(t, _)| owner(t) == r)
                .collect();
            if held.is_empty() {
                continue;
            }
            let split = held.len() < parts.len();
            let group = if split { k } else { apply_group };
            let v_rows = parts.iter().map(|(_, part)| part.rows).sum();
            {
                let (input, output) = (stored.clone(), factors.clone());
                f.task(
                    Priority::High,
                    &[stored.read(), factors.write()],
                    move |ctx| {
                        ctx.write(&output)
                            .set(&ctx.read(&input), band, v_rows, k, group);
                    },
                );
            }

            for (j, projections) in projections.iter().enumerate() {
                let tiles: Vec<(Handle<'_, T>, Part)> = held
                    .iter()
                    .map(|&(t, part)| {
                        let i = rows.local_tile(t).expect("local tile");
                        (e_tiles[i + j * rows.local_tiles()].clone(), part)
                    })
                    .collect();
                if split {
                    let peer = parts
                        .iter()
                        .map(|&(t, _)| owner(t))
                        .find(|&p| p != r)
                        .expect("two ranks");
                    let (tile, part) = &tiles[0];
                    let cols = local_width(dist_e.cols, j);
                    let ranks = (r, peer);
                    let len = k * cols;
                    update_split(
                        f,
                        col,
                        &mut tags,
                        ranks,
                        factors,
                        tile,
                        *part,
                        projections,
                        len,
                    );
                } else {
                    update_local(f, factors, tiles);
                }
            }
        }
    })
}

/// Number of columns of a local tile.
fn local_width(axis: Axis, local: usize) -> usize {
    let global = axis.global_tile(local).expect("local tile");
    axis.tile_range(global).expect("tile in range").len()
}

/// Apply a block to one or two tiles of this rank.
fn update_local<'env, T: TridiagScalar>(
    f: &mut Flow<'_, 'env>,
    factors: &Data<Factors<T>>,
    tiles: Vec<(Handle<'env, T>, Part)>,
) {
    let mut accesses: Vec<_> = tiles.iter().map(|(tile, _)| tile.write()).collect();
    accesses.push(factors.read());
    let (held, input) = (tiles.clone(), factors.clone());
    f.task(Priority::Normal, &accesses, move |ctx| {
        let mut guards: Vec<_> = held.iter().map(|(tile, _)| ctx.write(tile)).collect();
        let mut parts: Vec<_> = guards
            .iter_mut()
            .zip(&held)
            .map(|(tile, &(_, part))| {
                let tile = tile.get_mut().expect("unpoisoned tile").as_mut();
                (part.first, part.of(tile))
            })
            .collect();
        apply(&ctx.read(&input), &mut parts);
    });
}

/// Apply a block to the tile of this rank, the other tile being changed by
/// `peer`: the ranks exchange their parts, of `len` elements, of `V^H E`.
#[allow(clippy::too_many_arguments)]
fn update_split<'env, T: TridiagScalar>(
    f: &mut Flow<'_, 'env>,
    col: &Chain<Communicator<'env>>,
    tags: &mut TagBook,
    (me, peer): (usize, usize),
    factors: &Data<Factors<T>>,
    tile: &Handle<'env, T>,
    part: Part,
    [own, other]: &[Buffer<T>; 2],
    len: usize,
) {
    {
        let (input, source, output) = (factors.clone(), tile.clone(), own.clone());
        f.task(
            Priority::High,
            &[factors.read(), tile.read(), own.write()],
            move |ctx| {
                let tile = ctx.read(&source);
                let tile = tile.try_read().expect("unlocked tile");
                let e = tile
                    .as_ref()
                    .submatrix(part.offset, 0, part.rows, tile.ncols());
                let mut out = ctx.write(&output);
                out.clear();
                out.resize(len, T::ZERO);
                project(&ctx.read(&input), part.first, e, &mut out);
            },
        );
    }
    let (tag, token) = tags.next_send(f, me, peer);
    send(f, col, peer, tag, own, &[&token], Clone::clone);
    let (tag, token) = tags.next_recv(f, peer, me);
    receive(f, col, peer, tag, len, other, &[&token], |data, out| {
        *out = data;
    });
    let (input, output) = (factors.clone(), tile.clone());
    let (first, second) = (own.clone(), other.clone());
    f.task(
        Priority::High,
        &[factors.read(), own.write(), other.read(), tile.write()],
        move |ctx| {
            // The sum is the same on both ranks, because addition commutes.
            let mut w2 = ctx.write(&first);
            for (x, &y) in w2.iter_mut().zip(ctx.read(&second).iter()) {
                *x += y;
            }
            let mut tile = ctx.write(&output);
            let tile = tile.get_mut().expect("unpoisoned tile").as_mut();
            subtract(&ctx.read(&input), part.first, part.of(tile), &w2);
        },
    );
}
