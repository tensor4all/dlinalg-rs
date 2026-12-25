// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from solveRank1ProblemDist in
// include/dlaf/eigensolver/tridiag_solver/merge.h in DLA-Future at 09fe442.
//! Eigenvectors of the deflated rank-one problem, by a gang.
//!
//! The work is divided by local tile columns, whatever the number of members,
//! and partial products are combined in the order of these columns. Results
//! therefore do not depend on the number of workers (rule G3 of the design
//! decides when the gang starts, not how it computes).

use colmat::{ColRef, linalg::evd::secular::secular_root};
use dlinalg_flow::{Cancelled, Chain, Data, Flow, Member};
use mpi::collective::SystemOperation;

use super::{Layout, Merge, Solver, SolverReal, block};
use crate::{mpi::Communicator, tile_tasks::Handle};

/// What the gang computes for one local tile column.
#[derive(Clone, Default)]
pub(super) struct Part<T> {
    /// The roots of its columns.
    roots: Vec<T>,
    /// Its factor of the squared weight of each local row.
    products: Vec<T>,
    /// For each column a power of two near its largest local entry, or zero.
    scales: Vec<T>,
    /// The local share of the squared norm of each column divided by its scale.
    squares: Vec<T>,
}

/// One local tile column of `e2`.
#[derive(Clone)]
struct Column<'env, T> {
    /// Local tile column.
    index: usize,
    tiles: Vec<Handle<'env, T>>,
    part: Data<Part<T>>,
}

struct Body<'env, T> {
    layout: Layout,
    merge: Merge<T>,
    columns: Vec<Column<'env, T>>,
    /// For each local row its new weight, then for each column its inverse norm.
    reduced: Data<Vec<T>>,
    row: Chain<Communicator<'env>>,
    col: Chain<Communicator<'env>>,
}

impl<'env, T: SolverReal> Solver<'env, T> {
    /// Solve the rank-one problem of the plan: eigenvalues to `merge.system`,
    /// eigenvectors to the leading `local_kept` local columns of `e2`.
    pub(super) fn solve_rank_one(&self, f: &mut Flow<'_, 'env>, merge: &Merge<T>) {
        let slot = &self.slots[merge.slot];
        let columns: Vec<_> = merge
            .local_cols
            .clone()
            .map(|j| Column {
                index: j,
                tiles: merge
                    .local_rows
                    .clone()
                    .map(|i| self.e2[self.layout.at(i, j)].clone())
                    .collect(),
                part: slot.parts[j].clone(),
            })
            .collect();
        let mut accesses: Vec<_> = block(&self.layout, &self.e2, merge)
            .map(Data::write)
            .collect();
        let parts = &slot.parts[merge.local_cols.clone()];
        accesses.extend(parts.iter().map(Data::write));
        accesses.extend([
            merge.plan.read(),
            merge.system.write(),
            slot.reduced.write(),
            slot.row.exclusive(),
            slot.col.exclusive(),
        ]);
        let body = Body {
            layout: self.layout,
            merge: merge.clone(),
            columns,
            reduced: slot.reduced.clone(),
            row: slot.row.clone(),
            col: slot.col.clone(),
        };
        let (layout, merge_) = (self.layout, merge.clone());
        f.gang(
            &accesses,
            move |ctx| {
                // At least two tile columns for each member.
                let plan = ctx.read(&merge_.plan);
                let used = merge_
                    .local_cols
                    .clone()
                    .filter(|&j| merge_.kept_in(&layout, &plan, j) > 0);
                used.count().div_ceil(2).max(1)
            },
            move |member| {
                // A cancelled run has nothing left to compute.
                let _ = body.run(member);
            },
        );
    }
}

impl<'env, T: SolverReal> Body<'env, T> {
    /// The tile columns of this member.
    fn mine(&self, member: &Member<'_, 'env>) -> impl Iterator<Item = &Column<'env, T>> {
        let (index, width) = (member.index(), member.width());
        self.columns.iter().skip(index).step_by(width)
    }

    fn all_reduce(
        &self,
        member: &Member<'_, 'env>,
        chain: &Chain<Communicator<'env>>,
        operation: fn() -> SystemOperation,
        buffer: Vec<T>,
    ) -> Result<Vec<T>, Cancelled> {
        member.comm(
            chain,
            move |comm| comm.all_reduce(operation(), buffer),
            |request| request.into_buffer(),
        )
    }

    fn run(&self, member: &Member<'_, 'env>) -> Result<(), Cancelled> {
        let leader = member.index() == 0;
        let plan = member.read(&self.merge.plan);
        let start = self.merge.elements.start;
        let n = self.merge.elements.len();
        if plan.kept == 0 {
            if leader {
                *member.write(&self.merge.system) = plan.system(vec![T::ZERO; n]);
            }
            return Ok(());
        }

        // The pole of every local row, `kept` or more for deflated ones.
        let rows: Vec<_> = self.merge.local_rows.clone().collect();
        let poles: Vec<&[usize]> = rows
            .iter()
            .map(|&i| {
                let range = self.layout.tile_rows(i);
                &plan.row_pole[range.start - start..range.end - start]
            })
            .collect();
        let offsets: Vec<usize> = poles
            .iter()
            .scan(0, |next, poles| {
                let offset = *next;
                *next += poles.len();
                Some(offset)
            })
            .collect();
        let local_rows: usize = poles.iter().map(|x| x.len()).sum();

        // The distances of the roots to the poles, and the factors of the
        // weights for which the computed roots are exact (Gu and Eisenstat).
        let d = &plan.poles[..plan.kept];
        for column in self.mine(member) {
            let width = self.merge.kept_in(&self.layout, &plan, column.index);
            let first = self.layout.tile_columns(column.index).start - start;
            let mut part = member.write(&column.part);
            part.products.clear();
            part.products.resize(local_rows, T::ONE);
            part.squares.clear();
            part.squares.resize(width, T::ZERO);
            part.scales.clear();
            part.scales.resize(width, T::ZERO);
            let roots: Vec<(T, T)> = (first..first + width)
                .map(|j| {
                    let root = plan.column_root[j];
                    let (d, z) = (ColRef::from_slice(d), ColRef::from_slice(&plan.weights));
                    secular_root(root, d, z, plan.rho)
                })
                .collect();
            part.roots.clear();
            part.roots
                .extend(roots.iter().map(|&(shift, mu)| shift + mu));
            for ((tile, poles), &offset) in column.tiles.iter().zip(&poles).zip(&offsets) {
                let tile = member.write(tile);
                let mut tile = tile.try_write().expect("unlocked tile");
                for (j, &(shift, mu)) in roots.iter().enumerate() {
                    let root = plan.column_root[first + j];
                    for (i, &pole) in poles.iter().enumerate() {
                        if pole >= plan.kept {
                            tile[(i, j)] = T::ZERO;
                            continue;
                        }
                        let distance = (d[pole] - shift) - mu;
                        tile[(i, j)] = distance;
                        let product = &mut part.products[offset + i];
                        *product *= if pole == root {
                            distance
                        } else {
                            distance / (d[pole] - d[root])
                        };
                    }
                }
            }
        }
        member.barrier()?;

        if leader {
            let mut products = vec![T::ONE; local_rows];
            let mut roots = vec![T::ZERO; n];
            for column in &self.columns {
                let part = member.read(&column.part);
                for (product, &factor) in products.iter_mut().zip(&part.products) {
                    *product *= factor;
                }
                let first = self.layout.tile_columns(column.index).start - start;
                roots[first..first + part.roots.len()].copy_from_slice(&part.roots);
            }
            let mut weights =
                self.all_reduce(member, &self.row, SystemOperation::product, products)?;
            // Every root comes from one rank, the others add zeros.
            let roots = self.all_reduce(member, &self.row, SystemOperation::sum, roots)?;
            *member.write(&self.merge.system) = plan.system(roots);
            for (weight, &pole) in weights.iter_mut().zip(poles.iter().copied().flatten()) {
                *weight = if pole < plan.kept {
                    weight.magnitude().root().with_sign(plan.weights[pole])
                } else {
                    T::ZERO
                };
            }
            *member.write(&self.reduced) = weights;
        }
        member.barrier()?;

        {
            let weights = member.read(&self.reduced);
            for column in self.mine(member) {
                let mut part = member.write(&column.part);
                let Part {
                    scales, squares, ..
                } = &mut *part;
                for ((tile, poles), &offset) in column.tiles.iter().zip(&poles).zip(&offsets) {
                    let tile = member.write(tile);
                    let mut tile = tile.try_write().expect("unlocked tile");
                    for (j, largest) in scales.iter_mut().enumerate() {
                        for (i, &pole) in poles.iter().enumerate() {
                            if pole < plan.kept {
                                let x = weights[offset + i] / tile[(i, j)];
                                tile[(i, j)] = x;
                                *largest = largest.max_value(x.magnitude());
                            }
                        }
                    }
                }
                // Not as in DLA-Future: an entry can exceed the square root of
                // the largest number, in f32 if a merge is small compared to
                // the matrix. Scaling by powers of two does not round.
                for scale in scales.iter_mut() {
                    *scale = scale.power_of_two();
                }
                for (tile, poles) in column.tiles.iter().zip(&poles) {
                    let tile = member.write(tile);
                    let tile = tile.try_read().expect("unlocked tile");
                    for (j, (&scale, square)) in scales.iter().zip(&mut *squares).enumerate() {
                        if scale == T::ZERO {
                            // Nothing here, or nothing that matters: the norm
                            // of the whole column is not that small.
                            continue;
                        }
                        for (i, &pole) in poles.iter().enumerate() {
                            if pole < plan.kept {
                                let x = tile[(i, j)] / scale;
                                *square += x * x;
                            }
                        }
                    }
                }
            }
        }
        member.barrier()?;

        if leader {
            let mut local_scales = Vec::with_capacity(plan.local_kept);
            let mut squares = Vec::with_capacity(plan.local_kept);
            for column in &self.columns {
                let part = member.read(&column.part);
                local_scales.extend_from_slice(&part.scales);
                squares.extend_from_slice(&part.squares);
            }
            // Bring the shares of all ranks to the largest scale of the column.
            let scales = self.all_reduce(
                member,
                &self.col,
                SystemOperation::max,
                local_scales.clone(),
            )?;
            for ((square, local), &scale) in squares.iter_mut().zip(local_scales).zip(&scales) {
                let ratio = local / scale;
                *square = *square * ratio * ratio;
            }
            let mut norms = self.all_reduce(member, &self.col, SystemOperation::sum, squares)?;
            for (x, scale) in norms.iter_mut().zip(scales) {
                *x = T::ONE / x.root() / scale;
            }
            *member.write(&self.reduced) = norms;
        }
        member.barrier()?;

        let norms = member.read(&self.reduced);
        for column in self.mine(member) {
            let width = self.merge.kept_in(&self.layout, &plan, column.index);
            if width == 0 {
                continue;
            }
            let offset = self.merge.local_offset(&self.layout, column.index);
            let norms = &norms[offset..][..width];
            for tile in &column.tiles {
                let tile = member.write(tile);
                let mut tile = tile.try_write().expect("unlocked tile");
                for (j, &norm) in norms.iter().enumerate() {
                    for i in 0..tile.nrows() {
                        tile[(i, j)] *= norm;
                    }
                }
            }
        }
        Ok(())
    }
}
