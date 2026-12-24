// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/band_to_tridiag/mc.h (HH_reflector,
// apply_HH_*, SweepWorker) in DLA-Future at 09fe442.
//! Sequential kernels of one bulge-chasing step on the compact band.
//!
//! The compact band stores column `j` of the lower triangle in `2b` entries,
//! entry `i - j` holding `(i, j)`. Consecutive columns are therefore a dense
//! matrix with leading dimension `2b - 1`, which holds every element up to
//! `2b - 1` below the diagonal: the band and the bulge.

use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::{
        matmul,
        triangular::{self, BlockStructure},
    },
};

use super::TridiagScalar;

/// The reflector carried by a sweep from one step to the next.
#[derive(Debug)]
pub(crate) struct Reflector<T> {
    pub(crate) tau: T,
    /// `v[0] == 1`; the first `size` entries are used.
    pub(crate) v: Vec<T>,
}

impl<T: TridiagScalar> Reflector<T> {
    pub(crate) fn new(band: usize) -> Self {
        Self {
            tau: T::ZERO,
            v: vec![T::ZERO; band],
        }
    }

    /// Generate the reflector which annihilates `x[1..]` against `x[0]`, taking
    /// it out of the band.
    fn generate(&mut self, x: &mut [T]) {
        self.tau = T::larfg(x);
        self.v[0] = T::ONE;
        self.v[1..x.len()].copy_from_slice(&x[1..]);
        x[1..].fill(T::ZERO);
    }

    /// Start a sweep from `column`, the compact storage of its column.
    pub(crate) fn start(&mut self, column: &mut [T], len: usize) {
        self.generate(&mut column[1..1 + len]);
    }
}

/// Scratch of one step, of `band` entries.
pub(crate) struct Work<T> {
    w: Vec<T>,
}

impl<T: TridiagScalar> Work<T> {
    pub(crate) fn new(band: usize) -> Self {
        Self {
            w: vec![T::ZERO; band],
        }
    }
}

fn vector<T>(x: &[T]) -> MatRef<'_, T> {
    MatRef::from_column_major_slice(x, x.len(), 1)
}

fn vector_mut<T>(x: &mut [T]) -> MatMut<'_, T> {
    let len = x.len();
    MatMut::from_column_major_slice_mut(x, len, 1)
}

/// One step. `window` holds the `n` compact columns from the first row of the
/// reflector on, `n` being its size; `m` rows of the band follow the diagonal
/// block. Applies the reflector from both sides, then, if `m > 1`, replaces it
/// by the one that removes the bulge this creates.
pub(crate) fn step<T: TridiagScalar>(
    window: &mut [T],
    band: usize,
    n: usize,
    m: usize,
    reflector: &mut Reflector<T>,
    work: &mut Work<T>,
) {
    let stride = 2 * band - 1;
    let tau = reflector.tau;
    let w = &mut work.w;
    {
        let v = vector(&reflector.v[..n]);
        let mut a = MatMut::from_column_major_slice_with_stride_mut(&mut *window, n, n, stride);
        // w = tau A v, from the lower triangle.
        triangular::matmul(
            vector_mut(&mut w[..n]),
            BlockStructure::Rectangular,
            Accum::Replace,
            a.as_ref(),
            BlockStructure::TriangularLower,
            v,
            BlockStructure::Rectangular,
            tau,
            Par::Seq,
        );
        triangular::matmul(
            vector_mut(&mut w[..n]),
            BlockStructure::Rectangular,
            Accum::Add,
            a.as_ref().adjoint(),
            BlockStructure::StrictTriangularUpper,
            v,
            BlockStructure::Rectangular,
            tau,
            Par::Seq,
        );
        let mut dot = [T::ZERO];
        matmul(
            vector_mut(&mut dot),
            Accum::Replace,
            vector(&w[..n]).adjoint(),
            v,
            T::ONE,
            Par::Seq,
        );
        let factor = T::MINUS_HALF * dot[0] * tau;
        for (w, &v) in w[..n].iter_mut().zip(&reflector.v[..n]) {
            *w += factor * v;
        }
        // A -= w v^H + v w^H.
        for (left, right) in [(&w[..n], &reflector.v[..n]), (&reflector.v[..n], &w[..n])] {
            triangular::matmul(
                a.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Add,
                vector(left),
                BlockStructure::Rectangular,
                vector(right).adjoint(),
                BlockStructure::Rectangular,
                T::MINUS_ONE,
                Par::Seq,
            );
        }
        for j in 0..n {
            a[(j, j)] = a[(j, j)].real_only();
        }
    }
    if m == 0 {
        return;
    }
    // Rows below the diagonal block, from the right.
    {
        let v = vector(&reflector.v[..n]);
        let mut a =
            MatMut::from_column_major_slice_with_stride_mut(&mut window[n..], m, n, stride);
        matmul(
            vector_mut(&mut w[..m]),
            Accum::Replace,
            a.as_ref(),
            v,
            T::ONE,
            Par::Seq,
        );
        matmul(
            a.as_mut(),
            Accum::Add,
            vector(&w[..m]),
            v.adjoint(),
            -tau,
            Par::Seq,
        );
    }
    if m == 1 {
        return;
    }
    // The first column of the bulge gives the next reflector.
    reflector.generate(&mut window[n..n + m]);
    if n == 1 {
        return;
    }
    let v = vector(&reflector.v[..m]);
    let mut a = MatMut::from_column_major_slice_with_stride_mut(
        &mut window[n + stride..],
        m,
        n - 1,
        stride,
    );
    matmul(
        vector_mut(&mut w[..n - 1]),
        Accum::Replace,
        a.as_ref().adjoint(),
        v,
        T::ONE,
        Par::Seq,
    );
    matmul(
        a.as_mut(),
        Accum::Add,
        v,
        vector(&w[..n - 1]).adjoint(),
        -reflector.tau.conjugated(),
        Par::Seq,
    );
}
