// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/tridiag_solver/{merge.h,coltype.h,
// index_manipulation.h} in DLA-Future at 09fe442.
//! Deflation of the rank-one problem of a merge, and the index maps it needs.
//!
//! Everything here is sequential and computed alike by all ranks. Columns are
//! numbered from the start of the merged problem.

use super::SolverReal;

/// Eigenvalues of a subproblem whose eigenvectors are columns of `e0`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct System<T> {
    /// The eigenvalue of each column.
    pub(super) values: Vec<T>,
    /// The columns in ascending order of their eigenvalues.
    pub(super) order: Vec<usize>,
}

/// The rotation `(x, y) = (c x + s y, c y - s x)` of two columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Rotation<T> {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) c: T,
    pub(super) s: T,
}

/// Which rows of an eigenvector column can be nonzero, in the order in which
/// the columns are arranged for the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Upper,
    Dense,
    Lower,
    Deflated,
}

/// What a merge has to do once its deflation is known.
///
/// Columns of `e1` and rows of `e2` are in the *arranged* order: each rank
/// sorts the columns it owns by [`Kind`], so no column changes its rank.
/// *Poles* are numbered in ascending order, the deflated values after them.
#[derive(Clone, Debug, Default)]
pub(super) struct Plan<T> {
    /// The positive factor of the rank-one update.
    pub(super) rho: T,
    /// Applied to the columns of `e0` in this order.
    pub(super) rotations: Vec<Rotation<T>>,
    /// Number of values which are not deflated.
    pub(super) kept: usize,
    /// How many of them have columns on this rank; they come first there.
    pub(super) local_kept: usize,
    /// The `kept` poles in ascending order, then the deflated eigenvalues.
    pub(super) poles: Vec<T>,
    /// The `kept` entries of the update vector, in the order of the poles.
    pub(super) weights: Vec<T>,
    /// The column of `e0` which becomes each column of `e1`.
    pub(super) arrangement: Vec<usize>,
    /// The entry of `poles` belonging to each row of `e2`.
    pub(super) row_pole: Vec<usize>,
    /// The root (or, from `kept` on, the entry of `poles`) of each column.
    pub(super) column_root: Vec<usize>,
    /// Arranged columns from here on are not `Upper`.
    pub(super) first_not_upper: usize,
    /// Arranged columns from here on are `Lower` or deflated.
    pub(super) dense_end: usize,
    /// Arranged columns from here on are deflated.
    pub(super) kept_end: usize,
}

impl<T: SolverReal> Plan<T> {
    /// Plan the merge of `upper` and `lower`, coupled by the off-diagonal entry
    /// `rho`. `z` holds the last row of the upper and the first row of the lower
    /// eigenvector matrix. `owners` gives the rank of each column.
    pub(super) fn new(
        rho: T,
        upper: &System<T>,
        lower: &System<T>,
        mut z: Vec<T>,
        owners: &[usize],
        ranks: usize,
        rank: usize,
    ) -> Self {
        let split = upper.values.len();
        let n = split + lower.values.len();
        assert!(z.len() == n && owners.len() == n);
        // Two rows of norm one: normalize z, and move its factor to rho > 0.
        for (j, x) in z.iter_mut().enumerate() {
            *x *= T::SQRT_HALF;
            if j < split && rho < T::ZERO {
                *x = -*x;
            }
        }
        let rho = rho.magnitude() + rho.magnitude();
        let mut d = [&upper.values[..], &lower.values[..]].concat();
        let shifted: Vec<usize> = lower.order.iter().map(|&j| split + j).collect();
        let sorted = merge(&d, &upper.order, &shifted);

        // LAPACK 3.10 dlaed2 compares with the largest entry of z, which is
        // about one. Using rho instead keeps the criterion relative to the size
        // of this problem, which may be a small part of the matrix. The floor
        // is negligible in a matrix scaled to norm one; it keeps the distances
        // of the roots to the poles, by which the weights are divided, away
        // from underflow. Squares of the quotients can still overflow, so the
        // norms of the eigenvectors are computed with scaling.
        let largest = |x: &[T]| x.iter().fold(T::ZERO, |m, x| m.max_value(x.magnitude()));
        let tolerance = T::EIGHT_EPSILON * largest(&d).max_value(rho).max_value(T::SCALE_DOWN);
        let mut kinds = vec![Kind::Upper; n];
        kinds[split..].fill(Kind::Lower);
        let rotations = deflate(rho, tolerance, &sorted, &mut d, &mut z, &mut kinds);

        // Poles in ascending order. A rotation can move a deflated value past
        // its neighbours, so these are sorted again.
        let is_kept = |&j: &usize| kinds[j] != Kind::Deflated;
        let (mut by_value, mut deflated): (Vec<_>, Vec<_>) = sorted.into_iter().partition(is_kept);
        let kept = by_value.len();
        deflated.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).expect("finite eigenvalue"));
        by_value.append(&mut deflated);

        let mut columns = vec![Vec::new(); ranks];
        for (j, &owner) in owners.iter().enumerate() {
            columns[owner].push(j);
        }
        let mut pole_of = vec![0; n];
        let mut sources = vec![Vec::new(); ranks];
        for kind in [Kind::Upper, Kind::Dense, Kind::Lower, Kind::Deflated] {
            for (pole, &j) in by_value.iter().enumerate() {
                if kinds[j] == kind {
                    sources[owners[j]].push(j);
                    pole_of[j] = pole;
                }
            }
        }
        let mut arrangement = vec![0; n];
        for (columns, sources) in columns.iter().zip(&sources) {
            for (&to, &from) in columns.iter().zip(sources) {
                arrangement[to] = from;
            }
        }

        let row_pole: Vec<usize> = arrangement.iter().map(|&j| pole_of[j]).collect();
        let mut next = 0;
        let column_root = row_pole
            .iter()
            .map(|&pole| {
                if pole < kept {
                    next += 1;
                    next - 1
                } else {
                    pole
                }
            })
            .collect();
        let kind_at = |j: usize| kinds[arrangement[j]];
        let end = |found: Option<usize>| found.map_or(0, |j| j + 1);
        Self {
            rho,
            rotations,
            kept,
            local_kept: sources[rank].iter().filter(|&j| is_kept(j)).count(),
            poles: by_value.iter().map(|&j| d[j]).collect(),
            weights: by_value[..kept].iter().map(|&j| z[j]).collect(),
            first_not_upper: (0..n).find(|&j| kind_at(j) != Kind::Upper).unwrap_or(n),
            dense_end: end((0..n).rfind(|&j| matches!(kind_at(j), Kind::Upper | Kind::Dense))),
            kept_end: end((0..n).rfind(|&j| kind_at(j) != Kind::Deflated)),
            arrangement,
            row_pole,
            column_root,
        }
    }

    /// The merged eigenvalues, given the roots by column. Entries of deflated
    /// columns are ignored.
    pub(super) fn system(&self, mut roots: Vec<T>) -> System<T> {
        let mut position = vec![0; roots.len()];
        for (j, &root) in self.column_root.iter().enumerate() {
            position[root] = j;
            if root >= self.kept {
                roots[j] = self.poles[root];
            }
        }
        let (kept, deflated) = position.split_at(self.kept);
        let order = merge(&roots, kept, deflated);
        System {
            values: roots,
            order,
        }
    }
}

/// Merge two lists of indices, each sorted by the values they point to.
fn merge<T: PartialOrd>(values: &[T], a: &[usize], b: &[usize]) -> Vec<usize> {
    let (mut a, mut b) = (a.iter().peekable(), b.iter().peekable());
    let mut merged = Vec::with_capacity(a.len() + b.len());
    while let (Some(&&i), Some(&&j)) = (a.peek(), b.peek()) {
        if values[j] < values[i] {
            merged.push(j);
            b.next();
        } else {
            merged.push(i);
            a.next();
        }
    }
    merged.extend(a.chain(b));
    merged
}

/// Deflate entries of `z` which are negligible or which a rotation can make
/// zero because two values of `d` nearly agree.
fn deflate<T: SolverReal>(
    rho: T,
    tolerance: T,
    sorted: &[usize],
    d: &mut [T],
    z: &mut [T],
    kinds: &mut [Kind],
) -> Vec<Rotation<T>> {
    let mut rotations = Vec::new();
    let Some((&first, rest)) = sorted.split_first() else {
        return rotations;
    };
    let negligible = |z: T| (rho * z).magnitude() <= tolerance;
    let mut x = first;
    for &y in rest {
        if negligible(z[x]) {
            kinds[x] = Kind::Deflated;
            x = y;
            continue;
        }
        if negligible(z[y]) {
            kinds[y] = Kind::Deflated;
            continue;
        }
        let r = z[x].hypotenuse(z[y]);
        let (c, s) = (z[x] / r, z[y] / r);
        if (c * s * (d[y] - d[x])).magnitude() > tolerance {
            x = y;
            continue;
        }
        (z[x], z[y]) = (r, T::ZERO);
        // Not as in DLA-Future: d[x] c^2 + d[y] s^2 rounds even for equal values,
        // and over many rotations d[x] could drift past a later pole. Moving it
        // up by a clamped amount keeps the poles in order.
        let (low, high) = (d[x], d[y]);
        let delta = (high - low) * s * s;
        d[x] = (low + delta).clamped(low, high);
        d[y] = (high - delta).clamped(low, high);
        rotations.push(Rotation { x, y, c, s });
        if kinds[x] != kinds[y] {
            kinds[x] = Kind::Dense;
        }
        kinds[y] = Kind::Deflated;
    }
    // Not in DLA-Future: the last candidate is unchecked if its predecessor was
    // negligible, and the root solver needs nonzero weights.
    if negligible(z[x]) {
        kinds[x] = Kind::Deflated;
    }
    rotations
}

#[cfg(test)]
mod tests;
