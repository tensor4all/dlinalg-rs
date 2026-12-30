//! Distributed dense linear algebra.

// INVARIANT: The planner stays internal until the layout and executor land (#44).
#[cfg_attr(not(test), allow(dead_code))]
mod cosma;
mod distribution;
mod matrix;
mod panel;

pub use distribution::{Axis, Distribution};
pub use matrix::{Matrix, MatrixMut, Tile};
pub use panel::{Panel, PanelAxis};

#[cfg(feature = "mpi")]
#[allow(unsafe_code)]
pub mod mpi;

#[cfg(feature = "mpi")]
mod cholesky;
#[cfg(feature = "mpi")]
pub use cholesky::{CholeskyReport, CholeskyScalar, cholesky};

#[cfg(feature = "mpi")]
mod multiplication;
#[cfg(feature = "mpi")]
pub use multiplication::{ProductScalar, gemm, gemm_adjoint_left, gemm_hermitian, scale_columns};

#[cfg(feature = "mpi")]
mod gen_to_std;
#[cfg(feature = "mpi")]
pub use gen_to_std::gen_to_std;

#[cfg(feature = "mpi")]
mod triangular;
#[cfg(feature = "mpi")]
pub use triangular::solve_lower_adjoint;

#[cfg(feature = "mpi")]
mod band_to_tridiag;
#[cfg(feature = "mpi")]
pub use band_to_tridiag::{BulgeBlocks, Real, TridiagScalar, Tridiagonal, band_to_tridiagonal};

#[cfg(feature = "mpi")]
mod tridiag_solver;
#[cfg(feature = "mpi")]
pub use tridiag_solver::{EigenvectorScalar, SolverReal, TridiagonalEigen, tridiagonal_eigen};

#[cfg(feature = "mpi")]
mod bt_band_to_tridiag;
#[cfg(feature = "mpi")]
pub use bt_band_to_tridiag::bt_band_to_tridiagonal;

#[cfg(feature = "mpi")]
mod bt_reduction_to_band;
#[cfg(feature = "mpi")]
pub use bt_reduction_to_band::bt_reduction_to_band;

#[cfg(feature = "mpi")]
mod tile_tasks;

#[cfg(feature = "mpi")]
mod band_reduction;
#[cfg(feature = "mpi")]
mod t_factor;
#[cfg(feature = "mpi")]
pub use band_reduction::{BandReduction, BandScalar, reduction_to_band};

#[cfg(feature = "mpi")]
mod panel_broadcast;
#[cfg(feature = "mpi")]
pub use panel_broadcast::{broadcast_panel, broadcast_panel_transposed};

#[cfg(feature = "mpi")]
mod eigensolver;
#[cfg(feature = "mpi")]
pub use eigensolver::{HermitianEigen, hermitian_eigensolver};

#[cfg(feature = "mpi")]
mod gen_eigensolver;
#[cfg(feature = "mpi")]
pub use gen_eigensolver::{
    GeneralizedEigensolverError, hermitian_generalized_eigensolver,
    hermitian_generalized_eigensolver_factorized,
};
