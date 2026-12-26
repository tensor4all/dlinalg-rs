// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/gen_eigensolver/impl.h in DLA-Future
// at 09fe442.

use std::{error::Error, fmt, ops::Range};

use dlinalg_flow::{Fatal, Options};
use threadteam::Exec;

use crate::{
    Distribution, EigenvectorScalar, MatrixMut,
    cholesky::{CholeskyScalar, cholesky},
    eigensolver::{
        HermitianEigen, combine_stats, hermitian_eigensolver, validate_eigensolver_inputs,
    },
    gen_to_std::gen_to_std,
    mpi::Grid,
    tile_tasks::{assert_aligned, assert_on_grid, assert_square},
    triangular::solve_lower_adjoint,
};

/// Error of [`hermitian_generalized_eigensolver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeneralizedEigensolverError {
    /// `B` is not positive definite. `info` is the order of the first leading
    /// minor that is not positive definite, as in LAPACK `potrf`, the same on
    /// all ranks.
    NotPositiveDefinite {
        /// One-based order of the first failing leading minor.
        info: usize,
    },
    /// Band-to-tridiagonal MPI pipeline or tag setup failed.
    Fatal(Fatal),
}

impl fmt::Display for GeneralizedEigensolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPositiveDefinite { info } => {
                write!(f, "B is not positive definite at leading minor {info}")
            }
            Self::Fatal(error) => error.fmt(f),
        }
    }
}

impl Error for GeneralizedEigensolverError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::NotPositiveDefinite { .. } => None,
            Self::Fatal(error) => Some(error),
        }
    }
}

impl From<Fatal> for GeneralizedEigensolverError {
    fn from(error: Fatal) -> Self {
        Self::Fatal(error)
    }
}

/// Check that `matrix_b` has the same square distribution as `matrix_a`.
fn validate_generalized_inputs(
    grid: &Grid<'_>,
    matrix_a: Distribution,
    matrix_b: Distribution,
    matrix_z: Distribution,
    columns: &Range<usize>,
) {
    validate_eigensolver_inputs(grid, matrix_a, matrix_z, columns);
    assert_square(matrix_b.rows, matrix_b.cols);
    assert_on_grid(matrix_b.rows, matrix_b.cols, grid);
    assert_aligned(matrix_a.rows, matrix_b.rows);
    assert_aligned(matrix_a.cols, matrix_b.cols);
    let (a_row_tile, _, _, _) = matrix_a.rows.layout();
    let (a_col_tile, _, _, _) = matrix_a.cols.layout();
    let (b_row_tile, _, _, row_offset) = matrix_b.rows.layout();
    let (b_col_tile, _, _, col_offset) = matrix_b.cols.layout();
    assert_eq!(a_row_tile, b_row_tile, "B needs the same row tiles as A");
    assert_eq!(a_col_tile, b_col_tile, "B needs the same column tiles as A");
    assert_eq!(
        (row_offset, col_offset),
        (0, 0),
        "B must start on a tile boundary"
    );
}

/// Shared generalized solve, assuming validated inputs and a factorized `B`.
fn solve_factorized<T: EigenvectorScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix_a: &mut MatrixMut<'_, T>,
    matrix_b: &mut MatrixMut<'_, T>,
    matrix_z: &mut MatrixMut<'_, T>,
    columns: Range<usize>,
) -> Result<HermitianEigen<T::Float>, Fatal> {
    let n = matrix_a.distribution().rows.len();
    let gen_stats = gen_to_std(exec, options, grid, matrix_a, matrix_b);
    let eigen = hermitian_eigensolver(exec, options, grid, matrix_a, matrix_z, columns.clone())?;
    let mut stats = combine_stats(gen_stats, eigen.stats);
    let solve_stats = solve_lower_adjoint(
        exec,
        options,
        grid,
        matrix_b,
        &mut matrix_z.submatrix_mut(0..n, columns),
    );
    stats = combine_stats(stats, solve_stats);
    Ok(HermitianEigen {
        eigenvalues: eigen.eigenvalues,
        stats,
    })
}

/// Solve the generalized Hermitian eigenproblem `A x = lambda B x` with `B`
/// already factorized as its lower Cholesky factor `L` (`B = L L^H`).
///
/// `matrix_a` holds the lower triangle of the Hermitian `A`; `matrix_b` holds
/// the lower triangle of `L` from [`cholesky`](crate::cholesky) and is not
/// modified. All eigenvalues are returned in ascending order on every rank,
/// and the eigenvectors in `columns` are written to `matrix_z`. The remaining
/// columns of `matrix_z` are not preserved and hold the tridiagonal problem's
/// eigenvectors after the call.
///
/// On return, `matrix_a` is destroyed: its lower triangle holds the band and
/// the reflectors of the reduction to band form. `matrix_b` is not modified.
///
/// The factorized `B` is reused, so repeated solves with the same `B` and
/// different `A` do not factorize it again. Passing the result of a full
/// [`hermitian_generalized_eigensolver`] call gives the same results.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Errors
/// Returns an error if the band-to-tridiagonal MPI pipeline or tag setup fails
/// on this rank or a peer rank. Pipeline setup failures in the other stages
/// panic, or end the job as configured by [`Grid::flow_options`].
///
/// # Panics
/// Panics if the matrices are not square with square tiles meeting on the
/// diagonal, do not start on a tile boundary, are not distributed over `grid`,
/// or are not aligned as required, or if `columns` is out of bounds.
///
/// # Example
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use dlinalg::{
///     Axis, Distribution, MatrixMut, cholesky,
///     hermitian_generalized_eigensolver_factorized, mpi::Grid,
/// };
/// use dlinalg_flow::Options;
/// use mpi::environment::Threading;
/// use threadteam::{Exec, Pool};
///
/// let (universe, _) =
///     mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
/// let grid = Grid::new(&universe, 1, 1)?;
/// let pool = Pool::builder().threads(2).build()?;
/// let mut exec = Exec::new(&pool, 2)?;
///
/// let n = 4;
/// let tile = 2;
/// let axis = |ranks: usize, rank: usize| Axis::new(n, tile, tile, ranks, rank, 0, 0);
/// let dist = Distribution {
///     rows: axis(1, 0),
///     cols: axis(1, 0),
/// };
/// let mut a = vec![0.0_f64; n * n];
/// let mut b = vec![0.0_f64; n * n];
/// for j in 0..n {
///     a[j + j * n] = (j + 1) as f64;
///     b[j + j * n] = 2.0;
///     for i in j + 1..n {
///         a[i + j * n] = 0.1;
///     }
/// }
/// let mut z = vec![0.0_f64; n * n];
/// let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, n);
/// let mut matrix_b = MatrixMut::from_scalapack(dist, &mut b, n);
/// let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, n);
/// let report = cholesky(&mut exec, Options::default(), &grid, &mut matrix_b);
/// assert_eq!(report.info, 0);
/// let result = hermitian_generalized_eigensolver_factorized(
///     &mut exec,
///     Options::default(),
///     &grid,
///     &mut matrix_a,
///     &mut matrix_b,
///     &mut matrix_z,
///     0..n,
/// )?;
///
/// let eps = 100.0 * n as f64 * f64::EPSILON;
/// assert!(result.eigenvalues.windows(2).all(|w| w[0] <= w[1]));
/// assert!((result.eigenvalues.iter().sum::<f64>() - 5.0).abs() <= eps * 10.0);
///
/// let a_entry = |i: usize, j: usize| if i == j { (i + 1) as f64 } else { 0.1 };
/// let b_entry = |i: usize, j: usize| if i == j { 2.0 } else { 0.0 };
/// let z = matrix_z.local();
/// let mut residual = 0.0;
/// let mut orthogonality = 0.0;
/// for j in 0..n {
///     for i in 0..n {
///         let az: f64 = (0..n).map(|k| a_entry(i, k) * z[(k, j)]).sum();
///         let bz: f64 = (0..n).map(|k| b_entry(i, k) * z[(k, j)]).sum();
///         residual += (az - result.eigenvalues[j] * bz).powi(2);
///     }
/// }
/// for j in 0..n {
///     for l in 0..n {
///         let dot: f64 = (0..n)
///             .map(|i| {
///                 let bz: f64 = (0..n).map(|k| b_entry(i, k) * z[(k, l)]).sum();
///                 z[(i, j)] * bz
///             })
///             .sum();
///         let expected = if j == l { 1.0 } else { 0.0 };
///         orthogonality += (dot - expected).powi(2);
///     }
/// }
/// let norm_a = (0..n)
///     .flat_map(|i| (0..n).map(move |j| a_entry(i, j).powi(2)))
///     .sum::<f64>()
///     .sqrt();
/// let norm_b = (0..n)
///     .flat_map(|i| (0..n).map(move |j| b_entry(i, j).powi(2)))
///     .sum::<f64>()
///     .sqrt();
/// assert!(residual.sqrt() <= eps * norm_a.max(norm_b));
/// assert!(orthogonality.sqrt() <= eps);
/// # Ok(())
/// # }
/// ```
pub fn hermitian_generalized_eigensolver_factorized<T: EigenvectorScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix_a: &mut MatrixMut<'_, T>,
    matrix_b: &mut MatrixMut<'_, T>,
    matrix_z: &mut MatrixMut<'_, T>,
    columns: Range<usize>,
) -> Result<HermitianEigen<T::Float>, Fatal> {
    validate_generalized_inputs(
        grid,
        matrix_a.distribution(),
        matrix_b.distribution(),
        matrix_z.distribution(),
        &columns,
    );
    solve_factorized(exec, options, grid, matrix_a, matrix_b, matrix_z, columns)
}

/// Solve the generalized Hermitian eigenproblem `A x = lambda B x`, factoring
/// `B` with [`cholesky`](crate::cholesky) first.
///
/// `matrix_a` holds the lower triangle of the Hermitian `A`; `matrix_b` holds
/// the lower triangle of the Hermitian positive definite `B` and is overwritten
/// with its lower Cholesky factor `L`. All eigenvalues are returned in
/// ascending order on every rank, and the eigenvectors in `columns` are
/// written to `matrix_z`; the remaining columns are not preserved.
///
/// On return, `matrix_a` is destroyed: its lower triangle holds the band and
/// the reflectors of the reduction to band form. If `B` is not positive
/// definite, the error carries the same `info` on every rank and `matrix_a` is
/// not modified. If a later stage fails with [`GeneralizedEigensolverError::Fatal`],
/// `matrix_a` and `matrix_b` may already have been overwritten.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. MPI errors end the job, as
/// configured by [`Grid::flow_options`], which is applied to `options`.
///
/// # Errors
/// Returns [`GeneralizedEigensolverError::NotPositiveDefinite`] with the same
/// `info` on all ranks if `B` is not positive definite, or
/// [`GeneralizedEigensolverError::Fatal`] if the band-to-tridiagonal MPI
/// pipeline or tag setup fails on this rank or a peer rank. Pipeline setup
/// failures in the other stages panic, or end the job as configured by
/// [`Grid::flow_options`].
///
/// # Panics
/// Panics if the matrices are not square with square tiles meeting on the
/// diagonal, do not start on a tile boundary, are not distributed over `grid`,
/// or are not aligned as required, or if `columns` is out of bounds.
///
/// # Example
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use dlinalg::{Axis, Distribution, MatrixMut, hermitian_generalized_eigensolver, mpi::Grid};
/// use dlinalg_flow::Options;
/// use mpi::environment::Threading;
/// use threadteam::{Exec, Pool};
///
/// let (universe, _) =
///     mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
/// let grid = Grid::new(&universe, 1, 1)?;
/// let pool = Pool::builder().threads(2).build()?;
/// let mut exec = Exec::new(&pool, 2)?;
///
/// let n = 4;
/// let tile = 2;
/// let axis = |ranks: usize, rank: usize| Axis::new(n, tile, tile, ranks, rank, 0, 0);
/// let dist = Distribution {
///     rows: axis(1, 0),
///     cols: axis(1, 0),
/// };
/// let mut a = vec![0.0_f64; n * n];
/// let mut b = vec![0.0_f64; n * n];
/// for j in 0..n {
///     a[j + j * n] = (j + 1) as f64;
///     b[j + j * n] = 2.0;
///     for i in j + 1..n {
///         a[i + j * n] = 0.1;
///     }
/// }
/// let mut z = vec![0.0_f64; n * n];
/// let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, n);
/// let mut matrix_b = MatrixMut::from_scalapack(dist, &mut b, n);
/// let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, n);
/// let result = hermitian_generalized_eigensolver(
///     &mut exec,
///     Options::default(),
///     &grid,
///     &mut matrix_a,
///     &mut matrix_b,
///     &mut matrix_z,
///     0..n,
/// )?;
///
/// let eps = 100.0 * n as f64 * f64::EPSILON;
/// assert!(result.eigenvalues.windows(2).all(|w| w[0] <= w[1]));
/// assert!((result.eigenvalues.iter().sum::<f64>() - 5.0).abs() <= eps * 10.0);
///
/// let a_entry = |i: usize, j: usize| if i == j { (i + 1) as f64 } else { 0.1 };
/// let b_entry = |i: usize, j: usize| if i == j { 2.0 } else { 0.0 };
/// let z = matrix_z.local();
/// let mut residual = 0.0;
/// let mut orthogonality = 0.0;
/// for j in 0..n {
///     for i in 0..n {
///         let az: f64 = (0..n).map(|k| a_entry(i, k) * z[(k, j)]).sum();
///         let bz: f64 = (0..n).map(|k| b_entry(i, k) * z[(k, j)]).sum();
///         residual += (az - result.eigenvalues[j] * bz).powi(2);
///     }
/// }
/// for j in 0..n {
///     for l in 0..n {
///         let dot: f64 = (0..n)
///             .map(|i| {
///                 let bz: f64 = (0..n).map(|k| b_entry(i, k) * z[(k, l)]).sum();
///                 z[(i, j)] * bz
///             })
///             .sum();
///         let expected = if j == l { 1.0 } else { 0.0 };
///         orthogonality += (dot - expected).powi(2);
///     }
/// }
/// let norm_a = (0..n)
///     .flat_map(|i| (0..n).map(move |j| a_entry(i, j).powi(2)))
///     .sum::<f64>()
///     .sqrt();
/// let norm_b = (0..n)
///     .flat_map(|i| (0..n).map(move |j| b_entry(i, j).powi(2)))
///     .sum::<f64>()
///     .sqrt();
/// assert!(residual.sqrt() <= eps * norm_a.max(norm_b));
/// assert!(orthogonality.sqrt() <= eps);
/// # Ok(())
/// # }
/// ```
pub fn hermitian_generalized_eigensolver<T: EigenvectorScalar + CholeskyScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix_a: &mut MatrixMut<'_, T>,
    matrix_b: &mut MatrixMut<'_, T>,
    matrix_z: &mut MatrixMut<'_, T>,
    columns: Range<usize>,
) -> Result<HermitianEigen<T::Float>, GeneralizedEigensolverError> {
    validate_generalized_inputs(
        grid,
        matrix_a.distribution(),
        matrix_b.distribution(),
        matrix_z.distribution(),
        &columns,
    );
    let report = cholesky(exec, options, grid, matrix_b);
    if report.info != 0 {
        return Err(GeneralizedEigensolverError::NotPositiveDefinite { info: report.info });
    }
    let result = solve_factorized(exec, options, grid, matrix_a, matrix_b, matrix_z, columns)?;
    Ok(HermitianEigen {
        eigenvalues: result.eigenvalues,
        stats: combine_stats(report.stats, result.stats),
    })
}
