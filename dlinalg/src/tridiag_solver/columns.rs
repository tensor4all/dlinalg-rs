// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/tridiag_solver/rot.h and
// include/dlaf/permutations/general/impl.h (distributed CPU paths) in
// DLA-Future at 09fe442.
//! Givens rotations and permutations of distributed eigenvector columns.
//!
//! DLA-Future waits for MPI inside these tasks. Here each is an expansion into
//! tasks which pack, exchange, compute and unpack, separately for every local
//! row of tiles. All messages of an expansion use one tag. They start in one
//! order common to all ranks, so messages between two ranks cannot be confused.

use std::{rc::Rc, sync::Arc};

use colmat::{ColMut, MatMut};
use dlinalg_flow::{Data, Flow, Priority, Use};

use super::{
    Merge, Position, Slot, Solver, SolverReal, block,
    deflation::{Plan, System},
};
use crate::tile_tasks::Handle;

const TAG: i32 = 0;

/// The column rotated against a local one.
#[derive(Clone, Copy)]
enum Partner {
    Local(Position),
    /// Column `.1` of the buffer received from the `.0`-th contributing rank.
    Received(usize, usize),
}

struct LocalRotation<T> {
    x: Position,
    y: Partner,
    c: T,
    s: T,
}

/// The distinct tile columns of `columns`, ascending.
fn tile_columns(columns: impl Iterator<Item = Position>) -> Vec<usize> {
    let mut tiles: Vec<_> = columns.map(|(tile, _)| tile).collect();
    tiles.sort_unstable();
    tiles.dedup();
    tiles
}

fn column<'a, T>(column: ColMut<'a, T>) -> &'a mut [T] {
    let column = column.try_as_col_major_mut();
    column.expect("column-major tile").as_slice_mut()
}

fn rotate<T: SolverReal>(x: &mut [T], y: &mut [T], c: T, s: T) {
    for (x, y) in x.iter_mut().zip(y) {
        (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
    }
}

/// Rotate two columns, with `y` in `tiles` or in the buffer of its rank.
fn apply<T: SolverReal>(
    rotation: &LocalRotation<T>,
    tiles: &mut [MatMut<'_, T>],
    buffers: &mut [impl AsMut<[T]>],
) {
    let &LocalRotation { x, y, c, s } = rotation;
    match y {
        Partner::Received(rank, index) => {
            let x = column(tiles[x.0].as_mut().col_mut(x.1));
            let start = index * x.len();
            rotate(x, &mut buffers[rank].as_mut()[start..], c, s);
        }
        Partner::Local(y) if x.0 == y.0 => {
            let (x, y) = tiles[x.0].as_mut().two_cols_mut(x.1, y.1);
            rotate(column(x), column(y), c, s);
        }
        Partner::Local(y) => {
            let [a, b] = tiles.get_disjoint_mut([x.0, y.0]).expect("different tiles");
            let (x, y) = (a.as_mut().col_mut(x.1), b.as_mut().col_mut(y.1));
            rotate(column(x), column(y), c, s);
        }
    }
}

impl<'env, T: SolverReal> Solver<'env, T> {
    /// The tiles `tiles` of local tile row `i`.
    fn row_tiles(
        &self,
        matrix: &[Handle<'env, T>],
        i: usize,
        tiles: &[usize],
    ) -> Vec<Handle<'env, T>> {
        tiles
            .iter()
            .map(|&j| matrix[self.layout.at(i, j)].clone())
            .collect()
    }

    /// Copy columns of tile row `i` to a message, and send it to column rank `to`.
    fn send_columns(
        &self,
        f: &mut Flow<'_, 'env>,
        slot: &Slot<'env, T>,
        matrix: &[Handle<'env, T>],
        i: usize,
        columns: &Arc<Vec<Position>>,
        to: usize,
    ) {
        let buffer = &slot.outgoing[to][i];
        let tiles = tile_columns(columns.iter().copied());
        let sources = self.row_tiles(matrix, i, &tiles);
        let mut accesses: Vec<_> = sources.iter().map(Data::read).collect();
        accesses.push(buffer.write());
        let (inputs, output, columns) = (sources.clone(), buffer.clone(), columns.clone());
        f.task(Priority::High, &accesses, move |ctx| {
            let guards: Vec<_> = inputs.iter().map(|x| ctx.read(x)).collect();
            let guards: Vec<_> = guards
                .iter()
                .map(|x| x.try_read().expect("unlocked tile"))
                .collect();
            let mut packed = Vec::with_capacity(columns.len() * guards[0].nrows());
            for &(tile, inside) in columns.iter() {
                let tile = &guards[tiles.binary_search(&tile).expect("listed tile")];
                packed.extend((0..tile.nrows()).map(|row| tile[(row, inside)]));
            }
            *ctx.write(&output) = packed;
        });
        self.send(f, slot, buffer, to);
    }

    fn send(&self, f: &mut Flow<'_, 'env>, slot: &Slot<'env, T>, buffer: &Data<Vec<T>>, to: usize) {
        let input = buffer.clone();
        f.comm(
            &slot.row,
            Use::Exclusive,
            &[buffer.write()],
            move |comm, ctx| comm.send(to as i32, TAG, std::mem::take(&mut *ctx.write(&input))),
            |_, _| (),
        );
    }

    fn receive(
        &self,
        f: &mut Flow<'_, 'env>,
        slot: &Slot<'env, T>,
        buffer: &Data<Vec<T>>,
        from: usize,
        len: usize,
    ) {
        let output = buffer.clone();
        f.comm(
            &slot.row,
            Use::Exclusive,
            &[buffer.write()],
            move |comm, _| comm.receive(from as i32, TAG, vec![T::ZERO; len]),
            move |request, ctx| *ctx.write(&output) = request.into_buffer(),
        );
    }

    /// Copy a received message to columns of tile row `i`.
    fn unpack_columns(
        &self,
        f: &mut Flow<'_, 'env>,
        buffer: &Data<Vec<T>>,
        matrix: &[Handle<'env, T>],
        i: usize,
        columns: &Arc<Vec<Position>>,
    ) {
        let tiles = tile_columns(columns.iter().copied());
        let targets = self.row_tiles(matrix, i, &tiles);
        let mut accesses: Vec<_> = targets.iter().map(Data::write).collect();
        accesses.push(buffer.write());
        let (outputs, input, columns) = (targets.clone(), buffer.clone(), columns.clone());
        f.task(Priority::High, &accesses, move |ctx| {
            let packed = std::mem::take(&mut *ctx.write(&input));
            let guards: Vec<_> = outputs.iter().map(|x| ctx.write(x)).collect();
            let mut guards: Vec<_> = guards
                .iter()
                .map(|x| x.try_write().expect("unlocked tile"))
                .collect();
            let rows = guards[0].nrows();
            for (&(tile, inside), packed) in columns.iter().zip(packed.chunks_exact(rows)) {
                let tile = &mut guards[tiles.binary_search(&tile).expect("listed tile")];
                column(tile.as_mut().col_mut(inside)).copy_from_slice(packed);
            }
        });
    }

    /// Pairs of different column ranks in the common order of the messages.
    fn rank_pairs(&self) -> impl Iterator<Item = (usize, usize)> + use<'env, T> {
        let ranks = self.layout.shape.1;
        (0..ranks)
            .flat_map(move |from| (0..ranks).map(move |to| (from, to)))
            .filter(|(from, to)| from != to)
    }

    /// Apply the rotations of the plan to the columns of `e0`.
    ///
    /// Rotations with the same `x` follow each other and no other rotation uses
    /// their columns. Therefore the owner of `x` can collect all columns `y`,
    /// rotate, and return them: the same volume as exchanging `x` and `y` for
    /// every rotation, in two messages.
    pub(super) fn rotate_columns(self: &Rc<Self>, f: &mut Flow<'_, 'env>, merge: &Rc<Merge<T>>) {
        let rows = merge.local_rows.clone();
        let slot = &self.slots[merge.slot];
        let mut scope: Vec<_> = block(&self.layout, &self.e0, merge)
            .map(Data::write)
            .collect();
        for buffers in slot.outgoing.iter().chain(&slot.incoming) {
            scope.extend(buffers[rows.clone()].iter().map(Data::write));
        }
        scope.push(slot.row.exclusive());
        let (this, merge_, plan) = (self.clone(), merge.clone(), merge.plan.clone());
        f.expand(&[merge.plan.read()], &scope, move |f, ctx| {
            this.expand_rotations(f, &merge_, &ctx.read(&plan));
        });
    }

    fn expand_rotations(&self, f: &mut Flow<'_, 'env>, merge: &Rc<Merge<T>>, plan: &Plan<T>) {
        let (rows, me) = (merge.local_rows.clone(), self.layout.coords.1);
        let slot = &self.slots[merge.slot];
        // By the other rank: columns lent to it, and the number borrowed from it.
        let mut lent = vec![Vec::new(); self.layout.shape.1];
        let mut borrowed = vec![0; self.layout.shape.1];
        let mut rotations = Vec::new();
        for rotation in &plan.rotations {
            let [x, y] = [rotation.x, rotation.y].map(|j| merge.elements.start + j);
            let [home, away] =
                [x, y].map(|j| self.layout.dist.cols.element_owner(j).expect("owner"));
            if home == me {
                let y = if away == me {
                    Partner::Local(self.layout.position(y))
                } else {
                    borrowed[away] += 1;
                    Partner::Received(away, borrowed[away] - 1)
                };
                rotations.push(LocalRotation {
                    x: self.layout.position(x),
                    y,
                    c: rotation.c,
                    s: rotation.s,
                });
            } else if away == me {
                lent[home].push(self.layout.position(y));
            }
        }
        let lent: Vec<_> = lent.into_iter().map(Arc::new).collect();

        for i in rows.clone() {
            for (away, home) in self.rank_pairs() {
                if away == me && !lent[home].is_empty() {
                    self.send_columns(f, slot, &self.e0, i, &lent[home], home);
                } else if home == me && borrowed[away] > 0 {
                    let len = borrowed[away] * self.row_sizes[i];
                    self.receive(f, slot, &slot.incoming[away][i], away, len);
                }
            }
        }
        if !rotations.is_empty() {
            // Number the contributing ranks and the tiles by their place in the
            // access list.
            let partners: Vec<_> = (0..borrowed.len()).filter(|&p| borrowed[p] > 0).collect();
            let tiles = tile_columns(rotations.iter().flat_map(|r| {
                let y = match r.y {
                    Partner::Local(y) => Some(y),
                    Partner::Received(..) => None,
                };
                std::iter::once(r.x).chain(y)
            }));
            let tile = |t: usize| tiles.binary_search(&t).expect("listed tile");
            for r in &mut rotations {
                r.x.0 = tile(r.x.0);
                match &mut r.y {
                    Partner::Local(y) => y.0 = tile(y.0),
                    Partner::Received(p, _) => {
                        *p = partners.binary_search(p).expect("listed rank");
                    }
                }
            }
            let rotations = Arc::new(rotations);
            for i in rows.clone() {
                let tiles = self.row_tiles(&self.e0, i, &tiles);
                let buffers: Vec<_> = partners
                    .iter()
                    .map(|&p| slot.incoming[p][i].clone())
                    .collect();
                let mut accesses: Vec<_> = tiles.iter().map(Data::write).collect();
                accesses.extend(buffers.iter().map(Data::write));
                let (tiles_, buffers_) = (tiles.clone(), buffers.clone());
                let rotations = rotations.clone();
                f.task(Priority::High, &accesses, move |ctx| {
                    let tiles: Vec<_> = tiles_.iter().map(|x| ctx.write(x)).collect();
                    let mut tiles: Vec<_> = tiles
                        .iter()
                        .map(|x| x.try_write().expect("unlocked tile"))
                        .collect();
                    let mut tiles: Vec<_> = tiles.iter_mut().map(|x| x.as_mut()).collect();
                    let mut buffers: Vec<_> = buffers_.iter().map(|x| ctx.write(x)).collect();
                    let mut buffers: Vec<_> =
                        buffers.iter_mut().map(|x| x.as_mut_slice()).collect();
                    for rotation in rotations.iter() {
                        apply(rotation, &mut tiles, &mut buffers);
                    }
                });
            }
        }
        for i in rows {
            for (home, away) in self.rank_pairs() {
                if home == me && borrowed[away] > 0 {
                    self.send(f, slot, &slot.incoming[away][i], away);
                } else if away == me && !lent[home].is_empty() {
                    let buffer = &slot.outgoing[home][i];
                    let len = lent[home].len() * self.row_sizes[i];
                    self.receive(f, slot, buffer, home, len);
                    self.unpack_columns(f, buffer, &self.e0, i, &lent[home]);
                }
            }
        }
    }

    /// Arrange the columns of `e0` in `e1`. No column changes its rank.
    pub(super) fn arrange_columns(self: &Rc<Self>, f: &mut Flow<'_, 'env>, merge: &Rc<Merge<T>>) {
        for j in merge.local_cols.clone() {
            for i in merge.local_rows.clone() {
                let first = merge.local_cols.start;
                let tiles: Vec<_> = merge.local_cols.clone().collect();
                let sources = self.row_tiles(&self.e0, i, &tiles);
                let target = &self.e1[self.layout.at(i, j)];
                let mut accesses: Vec<_> = sources.iter().map(Data::read).collect();
                accesses.extend([merge.plan.read(), target.write()]);
                let (output, plan) = (target.clone(), merge.plan.clone());
                let (layout, inputs) = (self.layout, sources.clone());
                let start = merge.elements.start;
                f.task(Priority::Normal, &accesses, move |ctx| {
                    let plan = ctx.read(&plan);
                    let output = ctx.write(&output);
                    let mut output = output.try_write().expect("unlocked tile");
                    for (to, global) in layout.tile_columns(j).enumerate() {
                        let from = start + plan.arrangement[global - start];
                        let (tile, inside) = layout.position(from);
                        let input = ctx.read(&inputs[tile - first]);
                        let input = input.try_read().expect("unlocked tile");
                        output
                            .as_mut()
                            .col_mut(to)
                            .copy_from(input.as_ref().col(inside));
                    }
                });
            }
        }
    }

    /// Sort the columns of `e0` by the eigenvalues `system`, into `e2`.
    pub(super) fn sort_columns(
        self: &Rc<Self>,
        f: &mut Flow<'_, 'env>,
        slot: usize,
        system: &Data<System<T>>,
    ) {
        let buffers = &self.slots[slot];
        let mut scope: Vec<_> = self.e0.iter().map(Data::read).collect();
        scope.extend(self.e2.iter().map(Data::write));
        for messages in buffers.outgoing.iter().chain(&buffers.incoming) {
            scope.extend(messages.iter().map(Data::write));
        }
        scope.push(buffers.row.exclusive());
        let (this, input) = (self.clone(), system.clone());
        f.expand(&[system.read()], &scope, move |f, ctx| {
            this.expand_sort(f, slot, &ctx.read(&input).order);
        });
    }

    fn expand_sort(&self, f: &mut Flow<'_, 'env>, slot: usize, order: &[usize]) {
        let me = self.layout.coords.1;
        let slot = &self.slots[slot];
        // By the other rank, in ascending order of the sorted columns.
        let mut outgoing = vec![Vec::new(); self.layout.shape.1];
        let mut incoming = outgoing.clone();
        let mut local = Vec::new();
        for (to, &from) in order.iter().enumerate() {
            let [source, target] =
                [from, to].map(|j| self.layout.dist.cols.element_owner(j).expect("owner"));
            if source == me && target == me {
                local.push((self.layout.position(from), self.layout.position(to)));
            } else if source == me {
                outgoing[target].push(self.layout.position(from));
            } else if target == me {
                incoming[source].push(self.layout.position(to));
            }
        }
        let [outgoing, incoming] =
            [outgoing, incoming].map(|x| x.into_iter().map(Arc::new).collect::<Vec<_>>());
        for i in 0..self.row_sizes.len() {
            for (from, to) in self.rank_pairs() {
                if from == me && !outgoing[to].is_empty() {
                    self.send_columns(f, slot, &self.e0, i, &outgoing[to], to);
                } else if to == me && !incoming[from].is_empty() {
                    let buffer = &slot.incoming[from][i];
                    let len = incoming[from].len() * self.row_sizes[i];
                    self.receive(f, slot, buffer, from, len);
                    self.unpack_columns(f, buffer, &self.e2, i, &incoming[from]);
                }
            }
            for copies in local.chunk_by(|a, b| a.1.0 == b.1.0) {
                let target = &self.e2[self.layout.at(i, copies[0].1.0)];
                let tiles = tile_columns(copies.iter().map(|x| x.0));
                let sources = self.row_tiles(&self.e0, i, &tiles);
                let mut accesses: Vec<_> = sources.iter().map(Data::read).collect();
                accesses.push(target.write());
                let (inputs, output) = (sources.clone(), target.clone());
                let copies = copies.to_vec();
                f.task(Priority::Normal, &accesses, move |ctx| {
                    let output = ctx.write(&output);
                    let mut output = output.try_write().expect("unlocked tile");
                    for ((tile, inside), (_, to)) in copies {
                        let tile = tiles.binary_search(&tile).expect("listed tile");
                        let input = ctx.read(&inputs[tile]);
                        let input = input.try_read().expect("unlocked tile");
                        let mut output = output.as_mut().col_mut(to);
                        output.copy_from(input.as_ref().col(inside));
                    }
                });
            }
        }
    }
}
