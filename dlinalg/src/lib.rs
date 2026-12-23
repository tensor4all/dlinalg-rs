//! Distributed dense linear algebra.

mod distribution;
mod matrix;
mod panel;

pub use distribution::{Axis, Distribution};
pub use matrix::{Matrix, MatrixMut, Tile};
pub use panel::{Panel, PanelAxis};
