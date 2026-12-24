//! Distributed dense linear algebra.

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
mod panel_broadcast;
#[cfg(feature = "mpi")]
pub use panel_broadcast::{broadcast_panel, broadcast_panel_transposed};
