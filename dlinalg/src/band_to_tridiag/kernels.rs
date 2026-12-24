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

use super::{Real, TridiagScalar};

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

/// The `rows` by `cols` block of compact columns which starts at `data[0]`.
fn block<T>(data: &mut [T], rows: usize, cols: usize, band: usize) -> MatMut<'_, T> {
    MatMut::from_column_major_slice_with_stride_mut(data, rows, cols, 2 * band - 1)
}

/// `w += tau A v` for the Hermitian `A`, of which the lower triangle is stored.
fn hemv<T: TridiagScalar>(w: &mut [T], a: MatRef<'_, T>, v: &[T], tau: T) {
    triangular::matmul(
        vector_mut(w),
        BlockStructure::Rectangular,
        Accum::Add,
        a,
        BlockStructure::TriangularLower,
        vector(v),
        BlockStructure::Rectangular,
        tau,
        Par::Seq,
    );
    triangular::matmul(
        vector_mut(w),
        BlockStructure::Rectangular,
        Accum::Add,
        a.adjoint(),
        BlockStructure::StrictTriangularUpper,
        vector(v),
        BlockStructure::Rectangular,
        tau,
        Par::Seq,
    );
}

/// `A -= w v^H + v w^H` on the lower triangle.
fn her2<T: TridiagScalar>(mut a: MatMut<'_, T>, w: &[T], v: &[T]) {
    for (left, right) in [(w, v), (v, w)] {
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
    for j in 0..v.len() {
        a[(j, j)] = a[(j, j)].real_only();
    }
}

/// `dst += alpha x y^H`.
fn ger<T: TridiagScalar>(dst: MatMut<'_, T>, x: &[T], y: &[T], alpha: T) {
    matmul(
        dst,
        Accum::Add,
        vector(x),
        vector(y).adjoint(),
        alpha,
        Par::Seq,
    );
}

/// Maximum component magnitude in the lower triangle of `a`.
fn max_lower<T: TridiagScalar>(a: MatRef<'_, T>) -> T::Float {
    let mut max = T::Float::ZERO;
    for j in 0..a.ncols() {
        for i in j..a.nrows() {
            max = max.max_value(a[(i, j)].max_component());
        }
    }
    max
}

/// Maximum component magnitude in the rectangular block `a`.
fn max_rect<T: TridiagScalar>(a: MatRef<'_, T>) -> T::Float {
    let mut max = T::Float::ZERO;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            max = max.max_value(a[(i, j)].max_component());
        }
    }
    max
}

/// Scale the lower triangle of `a` by `factor`.
fn scale_lower<T: TridiagScalar>(mut a: MatMut<'_, T>, factor: T::Float) {
    for j in 0..a.ncols() {
        for i in j..a.nrows() {
            a[(i, j)] = a[(i, j)].scale_real(factor);
        }
    }
}

/// Scale every entry of the rectangular block `a` by `factor`.
fn scale_rect<T: TridiagScalar>(mut a: MatMut<'_, T>, factor: T::Float) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            a[(i, j)] = a[(i, j)].scale_real(factor);
        }
    }
}

/// Choose an exact power-of-two `(down_or_up, inverse)` pair when `max` is
/// large enough to risk intermediate overflow or small enough to risk
/// underflow. Returns `None` when no scaling is needed.
fn scale_factors<F: Real>(max: F) -> Option<(F, F)> {
    if max > F::OVERFLOW_THRESHOLD {
        Some((F::SCALE_DOWN, F::SCALE_UP))
    } else if max > F::ZERO && max < F::UNDERFLOW_THRESHOLD {
        Some((F::SCALE_UP, F::SCALE_DOWN))
    } else {
        None
    }
}

/// One step on the `n` compact columns from the first row of the reflector on,
/// `n` being its size; `m` rows of the band follow the diagonal block. The
/// first `n1 >= 1` columns are in `head` and the others in `tail`, as when the
/// step lies across two blocks. Applies the reflector from both sides, then, if
/// `m > 1`, replaces it by the one that removes the bulge this creates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step<T: TridiagScalar>(
    head: &mut [T],
    tail: &mut [T],
    n1: usize,
    band: usize,
    n: usize,
    m: usize,
    reflector: &mut Reflector<T>,
    work: &mut Work<T>,
) {
    let n2 = n - n1;
    let tau = reflector.tau;
    let w = &mut work.w;
    if !tau.is_zero() {
        let mut max_diag = max_lower(block(head, n1, n1, band).as_ref());
        if n2 > 0 {
            max_diag = max_diag
                .max_value(max_rect(block(&mut head[n1..], n2, n1, band).as_ref()))
                .max_value(max_lower(block(tail, n2, n2, band).as_ref()));
        }
        if max_diag > T::Float::ZERO {
            let rescale = scale_factors(max_diag);
            if let Some((to_work, _)) = rescale {
                scale_lower(block(head, n1, n1, band), to_work);
                if n2 > 0 {
                    scale_rect(block(&mut head[n1..], n2, n1, band), to_work);
                    scale_lower(block(tail, n2, n2, band), to_work);
                }
            }
            let v = &reflector.v[..n];
            let (v1, v2) = v.split_at(n1);
            // w = tau A v - tau/2 (w^H v) v, from the lower triangle.
            w[..n].fill(T::ZERO);
            {
                let (w1, w2) = w[..n].split_at_mut(n1);
                hemv(w1, block(head, n1, n1, band).as_ref(), v1, tau);
                if n2 > 0 {
                    let a21 = block(&mut head[n1..], n2, n1, band);
                    matmul(
                        vector_mut(w1),
                        Accum::Add,
                        a21.as_ref().adjoint(),
                        vector(v2),
                        tau,
                        Par::Seq,
                    );
                    matmul(
                        vector_mut(w2),
                        Accum::Add,
                        a21.as_ref(),
                        vector(v1),
                        tau,
                        Par::Seq,
                    );
                    hemv(w2, block(tail, n2, n2, band).as_ref(), v2, tau);
                }
            }
            let mut dot = [T::ZERO];
            matmul(
                vector_mut(&mut dot),
                Accum::Replace,
                vector(&w[..n]).adjoint(),
                vector(v),
                T::ONE,
                Par::Seq,
            );
            let factor = T::MINUS_HALF * dot[0] * tau;
            for (w, &v) in w[..n].iter_mut().zip(v) {
                *w += factor * v;
            }
            // A -= w v^H + v w^H.
            let (w1, w2) = w[..n].split_at_mut(n1);
            her2(block(head, n1, n1, band), w1, v1);
            if n2 > 0 {
                let mut a21 = block(&mut head[n1..], n2, n1, band);
                ger(a21.as_mut(), w2, v1, T::MINUS_ONE);
                ger(a21, v2, w1, T::MINUS_ONE);
                her2(block(tail, n2, n2, band), w2, v2);
            }
            if let Some((_, back)) = rescale {
                scale_lower(block(head, n1, n1, band), back);
                if n2 > 0 {
                    scale_rect(block(&mut head[n1..], n2, n1, band), back);
                    scale_lower(block(tail, n2, n2, band), back);
                }
            }
        }
    }
    if m == 0 {
        return;
    }
    // Rows below the diagonal block, from the right.
    if !tau.is_zero() {
        let mut max_below = max_rect(block(&mut head[n..], m, n1, band).as_ref());
        if n2 > 0 {
            max_below =
                max_below.max_value(max_rect(block(&mut tail[n - n1..], m, n2, band).as_ref()));
        }
        if max_below > T::Float::ZERO {
            let rescale = scale_factors(max_below);
            if let Some((to_work, _)) = rescale {
                scale_rect(block(&mut head[n..], m, n1, band), to_work);
                if n2 > 0 {
                    scale_rect(block(&mut tail[n - n1..], m, n2, band), to_work);
                }
            }
            let (v1, v2) = reflector.v[..n].split_at(n1);
            w[..m].fill(T::ZERO);
            matmul(
                vector_mut(&mut w[..m]),
                Accum::Add,
                block(&mut head[n..], m, n1, band).as_ref(),
                vector(v1),
                T::ONE,
                Par::Seq,
            );
            if n2 > 0 {
                matmul(
                    vector_mut(&mut w[..m]),
                    Accum::Add,
                    block(&mut tail[n - n1..], m, n2, band).as_ref(),
                    vector(v2),
                    T::ONE,
                    Par::Seq,
                );
            }
            ger(block(&mut head[n..], m, n1, band), &w[..m], v1, -tau);
            if n2 > 0 {
                ger(block(&mut tail[n - n1..], m, n2, band), &w[..m], v2, -tau);
            }
            if let Some((_, back)) = rescale {
                scale_rect(block(&mut head[n..], m, n1, band), back);
                if n2 > 0 {
                    scale_rect(block(&mut tail[n - n1..], m, n2, band), back);
                }
            }
        }
    }
    if m == 1 {
        return;
    }
    // The first column of the bulge gives the next reflector.
    reflector.generate(&mut head[n..n + m]);
    let v = &reflector.v[..m];
    let factor = -reflector.tau.conjugated();
    if factor.is_zero() {
        return;
    }
    // H^H on the other columns, part by part.
    let left = |mut a: MatMut<'_, T>, w: &mut [T]| {
        let max_a = max_rect(a.as_ref());
        if max_a == T::Float::ZERO {
            return;
        }
        let rescale = scale_factors(max_a);
        if let Some((to_work, _)) = rescale {
            scale_rect(a.as_mut(), to_work);
        }
        matmul(
            vector_mut(w),
            Accum::Replace,
            a.as_ref().adjoint(),
            vector(v),
            T::ONE,
            Par::Seq,
        );
        ger(a.as_mut(), v, w, factor);
        if let Some((_, back)) = rescale {
            scale_rect(a, back);
        }
    };
    if n1 > 1 {
        let rest = &mut head[n + 2 * band - 1..];
        left(block(rest, m, n1 - 1, band), &mut w[..n1 - 1]);
    }
    if n2 > 0 {
        left(block(&mut tail[n - n1..], m, n2, band), &mut w[..n2]);
    }
}
