// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/matrix/{matrix.h,matrix_ref.h,tile.h,views.h,copy.h}
// in DLA-Future at 09fe442.

use std::{ops::Range, sync::RwLock};

use colmat::{MatMut, MatRef};

use crate::{Axis, Distribution};

/// Owned rank-local storage for a distributed matrix.
#[derive(Debug)]
pub struct Matrix<T> {
    distribution: Distribution,
    data: Vec<T>,
}

impl<T: Clone> Matrix<T> {
    /// Allocate a packed local column-major array filled with `value`.
    pub fn new(distribution: Distribution, value: T) -> Self {
        let (rows, cols) = distribution.local_shape();
        Self {
            distribution,
            data: vec![value; rows.checked_mul(cols).expect("local shape overflows")],
        }
    }
}

impl<T> Matrix<T> {
    /// Distribution of the matrix.
    pub fn distribution(&self) -> Distribution {
        self.distribution
    }

    /// Read-only view of the local elements.
    pub fn local(&self) -> MatRef<'_, T> {
        let (rows, cols) = self.distribution.local_shape();
        MatRef::from_column_major_slice_with_stride(&self.data, rows, cols, rows.max(1))
    }

    /// Borrow the storage as a distributed matrix view.
    pub fn view_mut(&mut self) -> MatrixMut<'_, T> {
        MatrixMut::from_scalapack(
            self.distribution,
            &mut self.data,
            self.distribution.rows.local_len().max(1),
        )
    }
}

/// Borrowed rank-local storage, possibly strided or restricted to a submatrix.
#[derive(Debug)]
pub struct MatrixMut<'a, T> {
    distribution: Distribution,
    local: MatMut<'a, T>,
}

/// A lock over a disjoint mutable tile. Use `try_read`/`try_write` inside tasks.
pub type Tile<'a, T> = RwLock<MatMut<'a, T>>;

impl<'a, T> MatrixMut<'a, T> {
    /// Borrow a local ScaLAPACK buffer in column-major order. The first element
    /// is the first *visible* local element, even for a nonzero offset. Padding
    /// and elements past the visible rectangle are not accessed.
    ///
    /// # Panics
    /// Panics if `ld` is smaller than `max(1, local_rows)` or not representable
    /// as `isize`, or if the buffer does not contain the last visible element.
    pub fn from_scalapack(distribution: Distribution, buffer: &'a mut [T], ld: usize) -> Self {
        let (rows, cols) = distribution.local_shape();
        assert!(ld >= rows.max(1) && isize::try_from(ld).is_ok());
        let local = MatMut::from_column_major_slice_with_stride_mut(buffer, rows, cols, ld);
        Self {
            distribution,
            local,
        }
    }

    /// Wrap the local elements of a matrix of the same distribution.
    #[cfg(feature = "mpi")]
    pub(crate) fn from_local(distribution: Distribution, local: MatMut<'a, T>) -> Self {
        assert_eq!((local.nrows(), local.ncols()), distribution.local_shape());
        Self {
            distribution,
            local,
        }
    }

    /// Distribution of the visible rectangle.
    pub fn distribution(&self) -> Distribution {
        self.distribution
    }

    /// Read-only view of the local elements.
    pub fn local(&self) -> MatRef<'_, T> {
        self.local.as_ref()
    }

    /// Exclusive view of the local elements.
    pub fn local_mut(&mut self) -> MatMut<'_, T> {
        self.local.as_mut()
    }

    /// Borrow a global rectangle, without copying or changing ownership.
    /// Indices in the returned view start at zero.
    ///
    /// # Panics
    /// Panics for reversed or out-of-bounds ranges.
    pub fn submatrix_mut(&mut self, rows: Range<usize>, cols: Range<usize>) -> MatrixMut<'_, T> {
        let parent = self.distribution;
        let distribution = parent.submatrix(rows.clone(), cols.clone());
        let (nr, nc) = distribution.local_shape();
        let r = parent.rows.local_element_prefix(rows.start);
        let c = parent.cols.local_element_prefix(cols.start);
        let local = self.local_mut().submatrix_mut(r, c, nr, nc);
        MatrixMut {
            distribution,
            local,
        }
    }

    /// The same view with its rows cut into tiles of size `tile`.
    #[cfg(feature = "mpi")]
    pub(crate) fn with_row_tiles(mut self, tile: usize) -> Self {
        self.distribution.rows = self.distribution.rows.retiled(tile);
        self
    }

    /// Split into disjoint local tiles, in tile-column-major order. The index
    /// of local tile `(r, c)` is `r + c * distribution.rows.local_tiles()`.
    pub fn into_tiles(self) -> Vec<Tile<'a, T>> {
        fn sizes(axis: Axis) -> impl Iterator<Item = usize> {
            (0..axis.local_tiles())
                .map(move |i| axis.tile_range(axis.global_tile(i).unwrap()).unwrap().len())
        }
        let mut tail = self.local;
        let mut tiles = Vec::new();
        if self.distribution.rows.local_tiles() == 0 {
            return tiles;
        }
        for width in sizes(self.distribution.cols) {
            let (mut stripe, rest) = tail.split_at_col_mut(width);
            tail = rest;
            for height in sizes(self.distribution.rows) {
                let (tile, rest) = stripe.split_at_row_mut(height);
                tiles.push(RwLock::new(tile));
                stripe = rest;
            }
        }
        tiles
    }

    /// Copy local elements from a ScaLAPACK buffer, keeping destination padding.
    /// The buffer and `ld` must satisfy the same contract as `from_scalapack`.
    pub fn copy_from_scalapack(&mut self, buffer: &[T], ld: usize)
    where
        T: Copy,
    {
        let (rows, cols) = self.distribution.local_shape();
        assert!(ld >= rows.max(1) && isize::try_from(ld).is_ok());
        let source = MatRef::from_column_major_slice_with_stride(buffer, rows, cols, ld);
        copy(source, self.local_mut());
    }

    /// Copy local elements to a ScaLAPACK buffer, keeping destination padding.
    /// The buffer and `ld` must satisfy the same contract as `from_scalapack`.
    pub fn copy_to_scalapack(&self, buffer: &mut [T], ld: usize)
    where
        T: Copy,
    {
        let mut dest = MatrixMut::from_scalapack(self.distribution, buffer, ld);
        copy(self.local(), dest.local_mut());
    }
}

fn copy<T: Copy>(source: MatRef<'_, T>, mut dest: MatMut<'_, T>) {
    for j in 0..source.ncols() {
        for i in 0..source.nrows() {
            dest[(i, j)] = source[(i, j)];
        }
    }
}
