// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/factorization/qr/t_factor_impl.h (distributed CPU
// path) in DLA-Future at 09fe442.
//! Triangular factor `T` of a block reflector `H_1 ... H_k = I - V T V^H`.

use std::sync::Mutex;

use colmat::{Accum, MatMut, MatRef, Par, linalg::matmul::matmul};
use dlinalg_flow::{Chain, Data, Flow};
use mpi::collective::SystemOperation;

use crate::{BandScalar, mpi::Communicator};

/// Submit the gang which computes the upper triangular `k` x `k` factor into
/// `t` (column-major, strictly lower part zero).
///
/// `v` holds the local row tiles of the well formed reflectors, each
/// column-major with `k` columns, with their row counts. `taus` holds the `k`
/// scalar factors. `col` is a column communicator spanning `col_ranks` ranks,
/// all of which must call this with the same `k` and `taus`.
///
/// Each tile is one part of the partial sum, so the result does not depend on
/// `width`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn t_factor<'env, T, R>(
    f: &mut Flow<'_, 'env>,
    col: &Chain<Communicator<'env>>,
    col_ranks: usize,
    v: Vec<(Data<Vec<T>>, usize)>,
    taus: &Data<R>,
    k: usize,
    t: &Data<Vec<T>>,
    width: usize,
) where
    T: BandScalar,
    R: AsRef<[T]> + Send + Sync + 'env,
{
    let width = width.min(v.len()).max(1);
    let mut accesses: Vec<_> = v.iter().map(|(tile, _)| tile.read()).collect();
    accesses.push(taus.read());
    accesses.push(t.write());
    accesses.push(col.exclusive());
    let parts: Vec<Mutex<Vec<T>>> = v.iter().map(|_| Mutex::new(Vec::new())).collect();
    let (tiles, factors, output, chain) = (v.clone(), taus.clone(), t.clone(), col.clone());
    f.gang(
        &accesses,
        move |_| width,
        move |member| {
            for p in (member.index()..tiles.len()).step_by(member.width()) {
                let (tile, rows) = &tiles[p];
                let tile = member.read(tile);
                let taus = member.read(&factors);
                *parts[p].lock().unwrap() = {
                    let v = MatRef::from_column_major_slice(&tile, *rows, k);
                    partial_sum(v, &(*taus).as_ref()[..k])
                };
            }
            if member.barrier().is_err() || member.index() != 0 {
                return;
            }
            let mut sum = vec![T::ZERO; k * k];
            for part in &parts {
                for (s, &x) in sum.iter_mut().zip(part.lock().unwrap().iter()) {
                    *s += x;
                }
            }
            if col_ranks > 1 {
                let Ok(reduced) = member.comm(
                    &chain,
                    move |comm| comm.all_reduce(SystemOperation::sum(), sum),
                    |request| request.into_buffer(),
                ) else {
                    return;
                };
                sum = reduced;
            }
            complete(&mut sum, &(*member.read(&factors)).as_ref()[..k]);
            *member.write(&output) = sum;
        },
    );
}

/// `T(0:j, j) = -tau(j) V(:, 0:j)^H V(:, j)` for the rows of one tile.
pub(crate) fn partial_sum<T: BandScalar>(v: MatRef<'_, T>, taus: &[T]) -> Vec<T> {
    let (rows, k) = (v.nrows(), taus.len());
    let mut t = vec![T::ZERO; k * k];
    let mut out = MatMut::from_column_major_slice_mut(&mut t, k, k);
    for (j, &tau) in taus.iter().enumerate().skip(1) {
        matmul(
            out.as_mut().submatrix_mut(0, j, j, 1),
            Accum::Add,
            v.submatrix(0, 0, rows, j).adjoint(),
            v.submatrix(0, j, rows, 1),
            -tau,
            Par::Seq,
        );
    }
    t
}

/// Set the diagonal and apply `T(0:j, j) = T(0:j, 0:j) T(0:j, j)` column by column.
pub(crate) fn complete<T: BandScalar>(t: &mut [T], taus: &[T]) {
    let k = taus.len();
    for (j, &tau) in taus.iter().enumerate() {
        t[j + j * k] = tau;
        // Ascending rows only read entries which are not yet overwritten.
        for i in 0..j {
            let mut x = T::ZERO;
            for l in i..j {
                x += t[i + l * k] * t[l + j * k];
            }
            t[i + j * k] = x;
        }
    }
}
