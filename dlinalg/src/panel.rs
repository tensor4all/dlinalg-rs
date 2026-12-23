// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/matrix/panel.h in DLA-Future at 09fe442.

use std::ops::Range;

use crate::{Distribution, MatrixMut};

/// Direction of a panel's long axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelAxis {
    /// Distributed like the matrix columns, replicated across process rows.
    Row,
    /// Distributed like the matrix rows, replicated across process columns.
    Column,
}

/// Reusable local storage for a row or column panel. The long axis follows
/// the parent distribution; the short axis is replicated for communication.
#[derive(Debug)]
pub struct Panel<T> {
    parent: Distribution,
    axis: PanelAxis,
    data: Vec<T>,
}

impl<T: Clone> Panel<T> {
    /// Create an empty workspace. Storage grows on first use and is retained.
    pub fn new(parent: Distribution, axis: PanelAxis) -> Self {
        Self {
            parent,
            axis,
            data: Vec::new(),
        }
    }

    /// Lend a panel of the given global rectangle. The short axis must fit
    /// inside one parent tile. Newly allocated entries are filled with `value`;
    /// existing entries are scratch and must be overwritten before reading.
    ///
    /// # Panics
    /// Panics for invalid ranges, a short axis spanning more than one tile,
    /// or an overflowing local allocation size.
    pub fn view_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
        value: T,
    ) -> MatrixMut<'_, T> {
        let mut dist = self.parent.submatrix(rows, cols);
        let short = match self.axis {
            PanelAxis::Row => &mut dist.rows,
            PanelAxis::Column => &mut dist.cols,
        };
        assert!(short.tiles() <= 1);
        *short = short.replicated();
        let (rows, cols) = dist.local_shape();
        let len = rows.checked_mul(cols).expect("local panel shape overflows");
        if self.data.len() < len {
            self.data.resize(len, value);
        }
        MatrixMut::from_scalapack(dist, &mut self.data, rows.max(1))
    }
}
