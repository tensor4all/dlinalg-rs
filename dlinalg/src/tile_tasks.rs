// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from the tile operations used by include/dlaf/solver/triangular/impl.h
// and include/dlaf/eigensolver/gen_to_std/impl.h in DLA-Future at 09fe442.

//! Tile tasks, tile kernels and workspaces shared by the algorithms.

use std::sync::RwLock;

use colmat::{MatMut, MatRef, traits::ComplexField};
use dlinalg_flow::{Data, Flow, Priority};

use crate::{Axis, Tile, mpi::Grid};

/// A tile handle registered in a run.
pub(crate) type Handle<'env, T> = Data<Tile<'env, T>>;

/// A column-major buffer backing one workspace tile.
pub(crate) struct Buffer<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: ComplexField> Buffer<T> {
    pub(crate) fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::zero_impl(); rows * cols],
        }
    }

    pub(crate) fn register<'env>(&'env mut self, f: &mut Flow<'_, 'env>) -> Handle<'env, T>
    where
        T: Send + Sync + 'env,
    {
        let tile = MatMut::from_column_major_slice_mut(&mut self.data, self.rows, self.cols);
        f.register(RwLock::new(tile))
    }
}

/// Sizes of the local tiles of an axis.
pub(crate) fn local_sizes(axis: Axis) -> Vec<usize> {
    (0..axis.local_tiles())
        .map(|i| {
            let global = axis.global_tile(i).expect("local tile");
            axis.tile_range(global).expect("tile in range").len()
        })
        .collect()
}

/// Panel widths differ only for a partial first or last tile, so two steps in
/// flight need at most four sets of workspaces. Returns the width of each set
/// and the set used by each step.
pub(crate) fn workspace_slots(axis: Axis) -> (Vec<usize>, Vec<usize>) {
    let mut keys = Vec::new();
    let slots = (0..axis.tiles())
        .map(|k| {
            let key = (axis.tile_range(k).expect("tile in range").len(), k % 2);
            keys.iter()
                .position(|&other| other == key)
                .unwrap_or_else(|| {
                    keys.push(key);
                    keys.len() - 1
                })
        })
        .collect();
    (keys.into_iter().map(|(width, _)| width).collect(), slots)
}

/// Check that `axis` is distributed over `ranks` processes with this one at
/// `rank`, as given by the grid.
pub(crate) fn assert_on_grid(rows: Axis, cols: Axis, grid: &Grid<'_>) {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let (_, row_ranks, row_rank, _) = rows.layout();
    let (_, col_ranks, col_rank, _) = cols.layout();
    assert!(
        (row_ranks, col_ranks, row_rank, col_rank)
            == (nr as usize, nc as usize, r as usize, c as usize),
        "matrix is not distributed over this grid"
    );
}

/// Check that the diagonal tiles of a square matrix are square.
pub(crate) fn assert_square(rows: Axis, cols: Axis) {
    assert_eq!(rows.len(), cols.len(), "matrix must be square");
    let (tile, _, _, offset) = rows.layout();
    let (col_tile, _, _, col_offset) = cols.layout();
    assert_eq!(tile, col_tile, "tiles must be square");
    assert_eq!(offset, col_offset, "tiles must meet on the diagonal");
}

/// Check that two axes have the same global tiles on the same ranks.
pub(crate) fn assert_aligned(a: Axis, b: Axis) {
    assert!(
        a.len() == b.len()
            && a.tiles() == b.tiles()
            && (0..a.tiles())
                .all(|k| a.tile_range(k) == b.tile_range(k) && a.tile_owner(k) == b.tile_owner(k)),
        "matrices are not aligned"
    );
}

/// Submit `kernel(target)`.
pub(crate) fn update0<'env, T: ComplexField + Send + Sync + 'env>(
    f: &mut Flow<'_, 'env>,
    priority: Priority,
    target: &Handle<'env, T>,
    kernel: impl FnOnce(MatMut<'_, T>) + Send + 'env,
) {
    let output = target.clone();
    f.task(priority, &[target.write()], move |ctx| {
        let tile = ctx.write(&output);
        let mut tile = tile.try_write().expect("unlocked tile");
        kernel(tile.as_mut());
    });
}

/// Submit `kernel(a, target)`.
pub(crate) fn update1<'env, T: ComplexField + Send + Sync + 'env>(
    f: &mut Flow<'_, 'env>,
    priority: Priority,
    a: &Handle<'env, T>,
    target: &Handle<'env, T>,
    kernel: impl FnOnce(MatRef<'_, T>, MatMut<'_, T>) + Send + 'env,
) {
    let (input, output) = (a.clone(), target.clone());
    f.task(priority, &[a.read(), target.write()], move |ctx| {
        let a = ctx.read(&input);
        let a = a.try_read().expect("unlocked tile");
        let tile = ctx.write(&output);
        let mut tile = tile.try_write().expect("unlocked tile");
        kernel(a.as_ref(), tile.as_mut());
    });
}

/// Submit `kernel(a, b, target)`.
pub(crate) fn update2<'env, T: ComplexField + Send + Sync + 'env>(
    f: &mut Flow<'_, 'env>,
    priority: Priority,
    a: &Handle<'env, T>,
    b: &Handle<'env, T>,
    target: &Handle<'env, T>,
    kernel: impl FnOnce(MatRef<'_, T>, MatRef<'_, T>, MatMut<'_, T>) + Send + 'env,
) {
    let (first, second, output) = (a.clone(), b.clone(), target.clone());
    f.task(
        priority,
        &[a.read(), b.read(), target.write()],
        move |ctx| {
            let a = ctx.read(&first);
            let a = a.try_read().expect("unlocked tile");
            let b = ctx.read(&second);
            let b = b.try_read().expect("unlocked tile");
            let tile = ctx.write(&output);
            let mut tile = tile.try_write().expect("unlocked tile");
            kernel(a.as_ref(), b.as_ref(), tile.as_mut());
        },
    );
}
