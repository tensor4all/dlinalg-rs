// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/eigensolver/impl.h and
// include/dlaf/eigensolver/internal/get_band_size.h in DLA-Future at 09fe442.

use std::ops::Range;

use dlinalg_flow::{Fatal, Options, Stats};
use threadteam::Exec;

use crate::{BulgeBlocks, EigenvectorScalar};
use crate::{
    Distribution, MatrixMut,
    band_reduction::reduction_to_band,
    band_to_tridiag::band_to_tridiagonal,
    bt_band_to_tridiag::bt_band_to_tridiagonal,
    bt_reduction_to_band::bt_reduction_to_band,
    mpi::Grid,
    tile_tasks::{assert_aligned, assert_on_grid, assert_square},
    tridiag_solver::tridiagonal_eigen,
};

/// The default minimum band width of DLA-Future's `eigensolver_min_band`.
const MIN_BAND: usize = 100;

/// Outcome of [`hermitian_eigensolver`] and the generalized solvers.
#[derive(Clone, Debug)]
pub struct HermitianEigen<R> {
    /// All `n` eigenvalues in ascending order, on every rank.
    pub eigenvalues: Vec<R>,
    /// Execution counts aggregated over the stages of the solve.
    ///
    /// `tasks`, `expansions`, `comms` and `gangs` are sums over the stages;
    /// `participants` and `peak_outer` are maxima; `team_refused` is the
    /// logical OR.
    pub stats: Stats,
}

/// Combine execution counts of consecutive stages.
pub(crate) fn combine_stats(mut a: Stats, b: Stats) -> Stats {
    a.participants = a.participants.max(b.participants);
    a.team_refused |= b.team_refused;
    a.tasks += b.tasks;
    a.expansions += b.expansions;
    a.comms += b.comms;
    a.gangs += b.gangs;
    a.peak_outer = a.peak_outer.max(b.peak_outer);
    a
}

/// DLA-Future's `getBandSize`: the smallest divisor of the tile size which is
/// at least [`MIN_BAND`], or the tile size itself if there is none.
fn band_size(tile: usize) -> usize {
    let mut divisor = tile / MIN_BAND;
    while divisor > 1 {
        if tile.is_multiple_of(divisor) {
            return tile / divisor;
        }
        divisor -= 1;
    }
    tile
}

/// Check the distribution and column range of a standard eigensolver call.
pub(crate) fn validate_eigensolver_inputs(
    grid: &Grid<'_>,
    matrix_a: Distribution,
    matrix_z: Distribution,
    columns: &Range<usize>,
) {
    let a = matrix_a;
    let z = matrix_z;
    assert_square(a.rows, a.cols);
    assert_on_grid(a.rows, a.cols, grid);
    let (a_row_tile, _, _, a_row_offset) = a.rows.layout();
    let (_, _, _, a_col_offset) = a.cols.layout();
    assert_eq!(
        (a_row_offset, a_col_offset),
        (0, 0),
        "matrix must start on a tile boundary"
    );
    assert_square(z.rows, z.cols);
    assert_on_grid(z.rows, z.cols, grid);
    assert_aligned(a.rows, z.rows);
    let (_, _, _, z_row_offset) = z.rows.layout();
    let (_, _, _, z_col_offset) = z.cols.layout();
    assert_eq!(
        (z_row_offset, z_col_offset),
        (0, 0),
        "eigenvectors must start on a tile boundary"
    );
    assert_eq!(
        a_row_tile,
        z.rows.layout().0,
        "eigenvectors need the same row tiles as the matrix"
    );
    assert!(
        columns.start <= columns.end && columns.end <= a.rows.len(),
        "eigenvector column range is out of bounds"
    );
}

/// Compute all eigenvalues and the eigenvectors in `columns` of the Hermitian
/// matrix `matrix_a`, reading only its lower triangle.
///
/// The eigenvectors of the full problem are written to `matrix_z` for the
/// columns in `columns`; the remaining columns are not preserved and hold the
/// tridiagonal eigenvectors after the call. `matrix_z` must be square with the
/// same rows as `matrix_a` and must be distributed over `grid`.
///
/// Unlike the public wrapper of DLA-Future at `09fe442`, which requires
/// `columns.start == 0`, any column range is supported, as in the internal
/// implementation that slices the back transformations.
///
/// On return, `matrix_a` is destroyed: its lower triangle holds the band and
/// the reflectors of the reduction to band form. Eigenvalues are returned in
/// ascending order on every rank.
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
/// or have mismatched rows or row tile sizes, or if `columns` is out of bounds.
///
/// # Example
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use dlinalg::{Axis, Distribution, MatrixMut, hermitian_eigensolver, mpi::Grid};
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
/// // A 4x4 Hermitian matrix with tile size 2, local column-major storage.
/// let n = 4;
/// let tile = 2;
/// let axis = |ranks: usize, rank: usize| Axis::new(n, tile, tile, ranks, rank, 0, 0);
/// let dist = Distribution {
///     rows: axis(1, 0),
///     cols: axis(1, 0),
/// };
/// let mut a = vec![0.0_f64; n * n];
/// for j in 0..n {
///     a[j + j * n] = (j + 1) as f64;
///     for i in j + 1..n {
///         a[i + j * n] = 0.1;
///     }
/// }
/// let mut z = vec![0.0_f64; n * n];
/// let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, n);
/// let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, n);
/// let result = hermitian_eigensolver(
///     &mut exec,
///     Options::default(),
///     &grid,
///     &mut matrix_a,
///     &mut matrix_z,
///     0..n,
/// )?;
///
/// let eps = 100.0 * n as f64 * f64::EPSILON;
/// assert!(result.eigenvalues.windows(2).all(|w| w[0] <= w[1]));
/// assert!((result.eigenvalues.iter().sum::<f64>() - 10.0).abs() <= eps * 10.0);
///
/// let a_entry = |i: usize, j: usize| if i == j { (i + 1) as f64 } else { 0.1 };
/// let z = matrix_z.local();
/// let mut residual = 0.0;
/// let mut orthogonality = 0.0;
/// for j in 0..n {
///     for i in 0..n {
///         let az: f64 = (0..n).map(|k| a_entry(i, k) * z[(k, j)]).sum();
///         residual += (az - result.eigenvalues[j] * z[(i, j)]).powi(2);
///     }
/// }
/// for j in 0..n {
///     for l in 0..n {
///         let dot: f64 = (0..n).map(|i| z[(i, j)] * z[(i, l)]).sum();
///         let expected = if j == l { 1.0 } else { 0.0 };
///         orthogonality += (dot - expected).powi(2);
///     }
/// }
/// let norm_a = (0..n)
///     .flat_map(|i| (0..n).map(move |j| a_entry(i, j).powi(2)))
///     .sum::<f64>()
///     .sqrt();
/// assert!(residual.sqrt() <= eps * norm_a);
/// assert!(orthogonality.sqrt() <= eps);
/// # Ok(())
/// # }
/// ```
pub fn hermitian_eigensolver<T: EigenvectorScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix_a: &mut MatrixMut<'_, T>,
    matrix_z: &mut MatrixMut<'_, T>,
    columns: Range<usize>,
) -> Result<HermitianEigen<T::Float>, Fatal> {
    validate_eigensolver_inputs(
        grid,
        matrix_a.distribution(),
        matrix_z.distribution(),
        &columns,
    );
    let n = matrix_a.distribution().rows.len();
    let tile = matrix_a.distribution().rows.layout().0;
    let band = band_size(tile);

    let reduction = reduction_to_band(exec, options, grid, matrix_a, band);
    let mut stats = reduction.stats;
    let tri = band_to_tridiagonal(exec, options, grid, matrix_a, band, BulgeBlocks::default())?;
    stats = combine_stats(stats, tri.stats);
    let eigen = tridiagonal_eigen(
        exec,
        options,
        grid,
        &tri.diagonal,
        &tri.off_diagonal,
        matrix_z,
    );
    stats = combine_stats(stats, eigen.stats);
    let mut z = matrix_z.submatrix_mut(0..n, columns);
    let back_band = bt_band_to_tridiagonal(exec, options, grid, band, &mut z, &tri.reflectors);
    stats = combine_stats(stats, back_band);
    let back_reduction =
        bt_reduction_to_band(exec, options, grid, band, &mut z, matrix_a, &reduction.taus);
    stats = combine_stats(stats, back_reduction);
    Ok(HermitianEigen {
        eigenvalues: eigen.eigenvalues,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::band_size;

    #[test]
    fn band_size_picks_a_divisor_at_least_the_minimum_band() {
        for (tile, expected) in [(200, 100), (250, 125), (256, 128), (300, 100), (301, 301)] {
            assert_eq!(band_size(tile), expected, "tile {tile}");
        }
    }
}
