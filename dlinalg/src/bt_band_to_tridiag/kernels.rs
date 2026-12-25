// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/bt_band_to_tridiag/impl.h
// (setupVWellFormed, computeTFactor, computeVW, ApplyHHTo*) in DLA-Future at
// 09fe442.
//! Sequential kernels applying one block of reflectors.

use colmat::{Accum, MatMut, MatRef, Par, linalg::matmul::matmul};

use crate::{
    TridiagScalar,
    t_factor::{complete, partial_sum},
};

/// The rows of a tile changed by a block, and the rows of `V` which do it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    /// First row in the tile.
    pub(crate) offset: usize,
    /// First row of `V`.
    pub(crate) first: usize,
    pub(crate) rows: usize,
}

impl Part {
    /// These rows of `tile`.
    pub(crate) fn of<T>(self, tile: MatMut<'_, T>) -> MatMut<'_, T> {
        let cols = tile.ncols();
        tile.submatrix_mut(self.offset, 0, self.rows, cols)
    }
}

/// A block of reflectors made ready for application: with `V` and `W` cut into
/// groups of columns, `Q = (I - W_0 V_0^H) (I - W_1 V_1^H) ...`.
#[derive(Debug)]
pub(crate) struct Factors<T> {
    rows: usize,
    k: usize,
    band: usize,
    /// Reflectors per group.
    group: usize,
    v: Vec<T>,
    /// `V T`, group by group.
    w: Vec<T>,
}

impl<T> Default for Factors<T> {
    fn default() -> Self {
        Self {
            rows: 0,
            k: 0,
            band: 1,
            group: 1,
            v: Vec::new(),
            w: Vec::new(),
        }
    }
}

impl<T: TridiagScalar> Factors<T> {
    /// Set up from the `k` reflectors in `stored`: columns of `band` elements,
    /// each the scalar factor followed by the reflector without its leading one.
    /// `V` has `rows` rows, which cuts the last reflectors at the matrix end.
    pub(crate) fn set(&mut self, stored: &[T], band: usize, rows: usize, k: usize, group: usize) {
        (self.rows, self.k, self.band, self.group) = (rows, k, band, group);
        self.v.clear();
        self.v.resize(rows * k, T::ZERO);
        self.w.clear();
        self.w.resize(rows * k, T::ZERO);
        for (j, (column, stored)) in self
            .v
            .chunks_exact_mut(rows)
            .zip(stored.chunks_exact(band))
            .enumerate()
        {
            let len = band.min(rows - j);
            column[j] = T::ONE;
            column[j + 1..j + len].copy_from_slice(&stored[1..len]);
        }
        for (first, cols, height) in self.groups() {
            let taus: Vec<T> = (first..first + cols).map(|j| stored[j * band]).collect();
            let v = MatRef::from_column_major_slice(&self.v, rows, k)
                .submatrix(first, first, height, cols);
            let mut t = partial_sum(v, &taus);
            complete(&mut t, &taus);
            matmul(
                MatMut::from_column_major_slice_mut(&mut self.w, rows, k)
                    .submatrix_mut(first, first, height, cols),
                Accum::Add,
                v,
                MatRef::from_column_major_slice(&t, cols, cols),
                T::ONE,
                Par::Seq,
            );
        }
    }

    /// The groups: first column (and row), number of columns and of rows.
    fn groups(&self) -> impl DoubleEndedIterator<Item = (usize, usize, usize)> + use<T> {
        let (rows, k, band, group) = (self.rows, self.k, self.band, self.group);
        (0..k.div_ceil(group)).map(move |g| {
            let first = g * group;
            let cols = group.min(k - first);
            (first, cols, (cols + band - 1).min(rows - first))
        })
    }

    fn v(&self) -> MatRef<'_, T> {
        MatRef::from_column_major_slice(&self.v, self.rows, self.k)
    }

    fn w(&self) -> MatRef<'_, T> {
        MatRef::from_column_major_slice(&self.w, self.rows, self.k)
    }
}

/// `E = Q E`, for `E` given in parts, each with the row of `V` it starts at.
pub(crate) fn apply<T: TridiagScalar>(factors: &Factors<T>, parts: &mut [(usize, MatMut<'_, T>)]) {
    let cols = parts.first().map_or(0, |(_, e)| e.ncols());
    let mut w2 = Vec::new();
    for (first, k, height) in factors.groups().rev() {
        // Rows of V in the group and in the part: the first one, that within
        // the part, and their number.
        let common = |start: usize, rows: usize| {
            let from = start.max(first);
            let to = (start + rows).min(first + height);
            (from, from - start, to.saturating_sub(from))
        };
        w2.clear();
        w2.resize(k * cols, T::ZERO);
        for (start, e) in parts.iter() {
            let (row, at, rows) = common(*start, e.nrows());
            if rows > 0 {
                matmul(
                    MatMut::from_column_major_slice_mut(&mut w2, k, cols),
                    Accum::Add,
                    factors.v().submatrix(row, first, rows, k).adjoint(),
                    e.as_ref().submatrix(at, 0, rows, cols),
                    T::ONE,
                    Par::Seq,
                );
            }
        }
        for (start, e) in parts.iter_mut() {
            let (row, at, rows) = common(*start, e.nrows());
            if rows > 0 {
                matmul(
                    e.as_mut().submatrix_mut(at, 0, rows, cols),
                    Accum::Add,
                    factors.w().submatrix(row, first, rows, k),
                    MatRef::from_column_major_slice(&w2, k, cols),
                    T::MINUS_ONE,
                    Par::Seq,
                );
            }
        }
    }
}

/// `W2 += V^H E` for a single group and the rows of `V` from `first` on.
pub(crate) fn project<T: TridiagScalar>(
    factors: &Factors<T>,
    first: usize,
    e: MatRef<'_, T>,
    w2: &mut [T],
) {
    let (k, rows, cols) = (factors.k, e.nrows(), e.ncols());
    debug_assert!(factors.group >= k);
    matmul(
        MatMut::from_column_major_slice_mut(w2, k, cols),
        Accum::Add,
        factors.v().submatrix(first, 0, rows, k).adjoint(),
        e,
        T::ONE,
        Par::Seq,
    );
}

/// `E -= W W2` for a single group and the rows of `W` from `first` on.
pub(crate) fn subtract<T: TridiagScalar>(
    factors: &Factors<T>,
    first: usize,
    e: MatMut<'_, T>,
    w2: &[T],
) {
    let (k, rows, cols) = (factors.k, e.nrows(), e.ncols());
    debug_assert!(factors.group >= k);
    matmul(
        e,
        Accum::Add,
        factors.w().submatrix(first, 0, rows, k),
        MatRef::from_column_major_slice(w2, k, cols),
        T::MINUS_ONE,
        Par::Seq,
    );
}
