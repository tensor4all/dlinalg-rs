// Derived from COSMA v2.8.4, 2df0432ce9b2863c556bb634f7b2c7d1f5b6fc1e,
// src/cosma/mapper.cpp (compute_sizes), layout.cpp and interval.cpp.
// Copyright (c) 2018, ETH Zürich.
// Copyright (c) 2021, Advanced Micro Devices, Inc.
// Copyright (c) 2018-2022, ETH Zürich.
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// See LICENSE in this directory.

//! Initial ownership before expansion and after reduction. No MPI or
//! intermediate dense matrix is needed to enumerate the transfers.

use super::{K, M, N, Plan, Split, interval};
use crate::{Axis, Distribution, MatrixMut};
use std::ops::Range;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Operand {
    A,
    B,
    C,
}

/// One sequential subproblem's share on one rank, in column-major order.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Bucket {
    pub(crate) rows: Range<usize>,
    pub(crate) cols: Range<usize>,
    pub(crate) offset: usize,
}

/// Initial packed layout for one operand and one destination rank.
pub(crate) struct Layout<'a> {
    plan: &'a Plan,
    rank: u32,
    row: usize,
    col: usize,
    count: u64,
}

impl Plan {
    pub(crate) fn layout(&self, operand: Operand, rank: u32) -> Layout<'_> {
        let (row, col) = match operand {
            Operand::A => (M, K),
            Operand::B => (K, N),
            Operand::C => (M, N),
        };
        // Only splits of a present axis create distinct sequential buckets.
        // Their product is bounded by the global u32 x u32 operand area.
        let count = if rank >= self.active {
            0
        } else {
            self.steps
                .iter()
                .filter_map(|&step| match step {
                    Split::Sequential(d, p) if d == row || d == col => Some(u64::from(p)),
                    _ => None,
                })
                .product()
        };
        Layout {
            plan: self,
            rank,
            row,
            col,
            count,
        }
    }
}

impl Layout<'_> {
    pub(crate) fn buckets(&self) -> impl Iterator<Item = Bucket> + '_ {
        let mut offset = 0usize;
        (0..self.count).map(move |mut index| {
            let mut domain = self.plan.shape.map(|len| 0..len);
            let mut group = 0..self.plan.active;
            let mut stride = self.count;
            for &step in &self.plan.steps {
                let branch = match step {
                    Split::Sequential(d, _) if d != self.row && d != self.col => continue,
                    Split::Sequential(_, p) => {
                        stride /= u64::from(p);
                        let i = index / stride;
                        index %= stride;
                        i as u32
                    }
                    Split::Parallel(_, p) => {
                        (self.rank - group.start) / ((group.end - group.start) / p)
                    }
                };
                (domain, group) = step.child(&domain, group, branch);
            }
            // Mapper::compute_sizes subdivides the missing-axis operand
            // on return from recursion. Decode the rank digits inside out.
            let mut cols = domain[self.col].clone();
            let mut rank = self.rank;
            for &step in self.plan.steps.iter().rev() {
                if let Split::Parallel(d, p) = step {
                    if d != self.row && d != self.col {
                        cols = interval(&cols, p, rank % p);
                    }
                    rank /= p;
                }
            }
            let rows = &domain[self.row];
            let bucket = Bucket {
                rows: rows.start as usize..rows.end as usize,
                cols: cols.start as usize..cols.end as usize,
                offset,
            };
            let area = bucket
                .rows
                .len()
                .checked_mul(bucket.cols.len())
                .expect("bucket area overflow");
            offset = offset.checked_add(area).expect("packed layout overflow");
            bucket
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.buckets().map(|b| b.rows.len() * b.cols.len()).sum()
    }

    /// Visit the contiguous column runs connecting one grid rank to this
    /// schedule rank. Both endpoints can derive the same order independently.
    pub(crate) fn runs(
        &self,
        dist: Distribution,
        mut visit: impl FnMut(Range<usize>, usize, Range<usize>),
    ) {
        assert_eq!(dist.rows.len(), self.plan.shape[self.row] as usize);
        assert_eq!(dist.cols.len(), self.plan.shape[self.col] as usize);
        for bucket in self.buckets() {
            let height = bucket.rows.len();
            for (cols, j) in tiles(dist.cols, bucket.cols) {
                for (rows, i) in tiles(dist.rows, bucket.rows.clone()) {
                    for c in cols.clone() {
                        let start = bucket.offset + c * height + rows.start;
                        visit(
                            i..i + rows.len(),
                            j + (c - cols.start),
                            start..start + rows.len(),
                        );
                    }
                }
            }
        }
    }

    /// Copy only the entries owned by this grid rank into the packed share.
    pub(crate) fn pack<T: Copy>(&self, source: &MatrixMut<'_, T>, packed: &mut [T]) {
        assert_eq!(packed.len(), self.len());
        let local = source.local();
        self.runs(source.distribution(), |rows, j, range| {
            for (i, value) in rows.zip(&mut packed[range]) {
                *value = local[(i, j)];
            }
        });
    }

    /// Restore this schedule rank's entries without touching other shares or padding.
    pub(crate) fn unpack<T: Copy>(&self, packed: &[T], target: &mut MatrixMut<'_, T>) {
        assert_eq!(packed.len(), self.len());
        let dist = target.distribution();
        let mut local = target.local_mut();
        self.runs(dist, |rows, j, range| {
            for (i, &value) in rows.zip(&packed[range]) {
                local[(i, j)] = value;
            }
        });
    }
}

/// Clipped tile range relative to the bucket, and start in local storage.
fn tiles(axis: Axis, range: Range<usize>) -> impl Iterator<Item = (Range<usize>, usize)> {
    let base = axis.local_element_prefix(range.start);
    let visible = axis.subaxis(range);
    (0..visible.local_tiles()).map(move |t| {
        let tile = visible.global_tile(t).expect("local tile");
        let span = visible.tile_range(tile).expect("visible tile");
        let start = base + visible.local_element_prefix(span.start);
        (span, start)
    })
}
