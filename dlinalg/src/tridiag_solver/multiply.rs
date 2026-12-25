// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/multiplication/general/impl.h (`callNN`,
// distributed) and multiplyEigenvectors in
// include/dlaf/eigensolver/tridiag_solver/merge.h in DLA-Future at 09fe442.
//! The product of the arranged eigenvectors with those of the rank-one problem.

use std::{ops::Range, rc::Rc};

use colmat::{Accum, MatRef, Par, linalg::matmul::matmul};
use dlinalg_flow::{Chain, Data, Flow, Priority, Use};

use super::{Merge, Solver, SolverReal, block, deflation::Plan};
use crate::{mpi::Communicator, tile_tasks::Handle};

/// The part of a tile which is broadcast, relative to the tile.
struct Piece {
    rows: Range<usize>,
    cols: Range<usize>,
}

fn intersect(a: &Range<usize>, b: Range<usize>) -> Range<usize> {
    let start = a.start.max(b.start);
    start..a.end.min(b.end).max(start)
}

/// Broadcast a piece of the tile `source`, present on the root only, to `target`.
fn broadcast<'env, T: SolverReal>(
    f: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    root: usize,
    source: Option<&Handle<'env, T>>,
    piece: Piece,
    target: &Data<Vec<T>>,
) {
    let mut accesses = vec![target.write()];
    accesses.extend(source.map(Data::read));
    let (input, output) = (source.cloned(), target.clone());
    f.comm(
        chain,
        Use::Exclusive,
        &accesses,
        move |comm, ctx| {
            let len = piece.rows.len() * piece.cols.len();
            let packed = if let Some(input) = &input {
                let tile = ctx.read(input);
                let tile = tile.try_read().expect("unlocked tile");
                let mut packed = Vec::with_capacity(len);
                for j in piece.cols {
                    packed.extend(piece.rows.clone().map(|i| tile[(i, j)]));
                }
                packed
            } else {
                vec![T::ZERO; len]
            };
            comm.broadcast(root as i32, packed)
        },
        move |request, ctx| *ctx.write(&output) = request.into_buffer(),
    );
}

impl<'env, T: SolverReal> Solver<'env, T> {
    /// `e0 = e1 e2`, keeping the deflated columns of `e1`.
    pub(super) fn multiply(self: &Rc<Self>, f: &mut Flow<'_, 'env>, merge: &Rc<Merge<T>>) {
        let slot = &self.slots[merge.slot];
        let mut scope: Vec<_> = block(&self.layout, &self.e0, merge)
            .map(Data::write)
            .collect();
        scope.extend(block(&self.layout, &self.e1, merge).map(Data::read));
        scope.extend(block(&self.layout, &self.e2, merge).map(Data::read));
        for step in 0..2 {
            let left = &slot.left[step][merge.local_rows.clone()];
            let right = &slot.right[step][merge.local_cols.clone()];
            scope.extend(left.iter().chain(right).map(Data::write));
        }
        scope.extend([slot.row.exclusive(), slot.col.exclusive()]);
        let (this, merge_, plan) = (self.clone(), merge.clone(), merge.plan.clone());
        f.expand(&[merge.plan.read()], &scope, move |f, ctx| {
            this.expand_product(f, &merge_, &ctx.read(&plan));
        });
    }

    fn expand_product(&self, f: &mut Flow<'_, 'env>, merge: &Merge<T>, plan: &Plan<T>) {
        let slot = &self.slots[merge.slot];
        let layout = self.layout;
        let (rows, cols) = (layout.dist.rows, layout.dist.cols);
        let (r, c) = layout.coords;
        let start = merge.elements.start;
        let is_upper = |i: usize| layout.tile_rows(i).start < merge.split;
        // Columns of `e1` which can be nonzero in the upper and the lower rows.
        let upper = 0..plan.dense_end;
        let lower = plan.first_not_upper..plan.kept_end;
        let widths: Vec<_> = merge
            .local_cols
            .clone()
            .map(|j| (j, merge.kept_in(&layout, plan, j)))
            .filter(|&(_, width)| width > 0)
            .collect();
        let mut fresh = vec![true; self.e0.len()];

        for k in merge.tiles.clone() {
            let global = cols.tile_range(k).expect("tile in range");
            let range = global.start - start..global.end - start;
            let used = intersect(&range, 0..plan.kept_end);
            if used.is_empty() {
                break;
            }
            let inside = |x: &Range<usize>| x.start - range.start..x.end - range.start;
            let (left, right) = (&slot.left[k % 2], &slot.right[k % 2]);

            let mut factors = Vec::new();
            for i in merge.local_rows.clone() {
                let half = if is_upper(i) { &upper } else { &lower };
                let piece = intersect(&range, half.clone());
                if piece.is_empty() {
                    continue;
                }
                let root = cols.tile_owner(k).expect("tile owner");
                let source = (root == c)
                    .then(|| &self.e1[layout.at(i, cols.local_tile(k).expect("local tile"))]);
                let height = self.row_sizes[i];
                let part = Piece {
                    rows: 0..height,
                    cols: inside(&piece),
                };
                broadcast(f, &slot.row, root, source, part, &left[i]);
                factors.push((i, height, piece));
            }
            for &(j, width) in &widths {
                let root = rows.tile_owner(k).expect("tile owner");
                let source = (root == r)
                    .then(|| &self.e2[layout.at(rows.local_tile(k).expect("local tile"), j)]);
                let part = Piece {
                    rows: inside(&used),
                    cols: 0..width,
                };
                broadcast(f, &slot.col, root, source, part, &right[j]);
            }
            for &(j, width) in &widths {
                for (i, height, piece) in &factors {
                    let (height, inner) = (*height, piece.len());
                    let skip = piece.start - used.start;
                    let depth = used.len();
                    let index = layout.at(*i, j);
                    let accum = if std::mem::take(&mut fresh[index]) {
                        Accum::Replace
                    } else {
                        Accum::Add
                    };
                    let target = &self.e0[index];
                    let (a, b, output) = (left[*i].clone(), right[j].clone(), target.clone());
                    f.task(
                        Priority::Normal,
                        &[left[*i].read(), right[j].read(), target.write()],
                        move |ctx| {
                            let (a, b) = (ctx.read(&a), ctx.read(&b));
                            let a = MatRef::from_column_major_slice(&a, height, inner);
                            let b = MatRef::from_column_major_slice(&b, depth, width);
                            let b = b.submatrix(skip, 0, inner, width);
                            let tile = ctx.write(&output);
                            let mut tile = tile.try_write().expect("unlocked tile");
                            let tile = tile.as_mut().submatrix_mut(0, 0, height, width);
                            matmul(tile, accum, a, b, T::ONE, Par::Seq);
                        },
                    );
                }
            }
        }

        for j in merge.local_cols.clone() {
            let kept = merge.kept_in(&layout, plan, j);
            for i in merge.local_rows.clone() {
                let index = layout.at(i, j);
                let zero = kept > 0 && fresh[index];
                if !zero && kept == self.col_sizes[j] {
                    continue;
                }
                let (source, target) = (&self.e1[index], &self.e0[index]);
                let (input, output) = (source.clone(), target.clone());
                f.task(
                    Priority::Normal,
                    &[source.read(), target.write()],
                    move |ctx| {
                        let input = ctx.read(&input);
                        let input = input.try_read().expect("unlocked tile");
                        let tile = ctx.write(&output);
                        let mut tile = tile.try_write().expect("unlocked tile");
                        let (mut product, mut deflated) = tile.as_mut().split_at_col_mut(kept);
                        if zero {
                            product.fill(T::ZERO);
                        }
                        let (_, input) = input.as_ref().split_at_col(kept);
                        deflated.copy_from(input);
                    },
                );
            }
        }
    }
}
