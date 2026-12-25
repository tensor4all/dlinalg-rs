// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/matrix/{distribution.h,util_distribution.h} and
// src/matrix/distribution.cpp in DLA-Future at 09fe442.

use std::ops::Range;

/// One axis of a block-cyclic distribution. All indices are zero-based.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    len: usize,
    block: usize,
    tile: usize,
    ranks: usize,
    rank: usize,
    source: usize,
    offset: usize,
}

impl Axis {
    /// Construct an axis. `source` owns block zero, before `offset` is applied.
    /// Tiles subdivide blocks, and the visible interval starts at `offset`.
    ///
    /// # Panics
    /// Panics for invalid ranks, zero sizes, a tile size not dividing the block
    /// size, or an overflowing interval endpoint.
    pub fn new(
        len: usize,
        block: usize,
        tile: usize,
        ranks: usize,
        rank: usize,
        source: usize,
        offset: usize,
    ) -> Self {
        assert!(tile != 0 && block != 0 && block.is_multiple_of(tile));
        assert!(rank < ranks && source < ranks);
        assert!(offset.checked_add(len).is_some());
        Self {
            len,
            block,
            tile,
            ranks,
            rank,
            source,
            offset,
        }
    }

    /// Size, rank count, own rank and offset of the first tile, for the
    /// algorithms' compatibility checks.
    #[cfg(feature = "mpi")]
    pub(crate) fn layout(self) -> (usize, usize, usize, usize) {
        (self.tile, self.ranks, self.rank, self.offset % self.tile)
    }

    /// Number of visible global elements.
    pub fn len(self) -> usize {
        self.len
    }

    /// Whether no global elements are visible.
    pub fn is_empty(self) -> bool {
        self.len == 0
    }

    fn distance(self) -> usize {
        if self.rank >= self.source {
            self.rank - self.source
        } else {
            self.ranks - (self.source - self.rank)
        }
    }

    // Counts owned indices below x, in element or tile units.
    fn prefix(self, x: usize, block: usize) -> usize {
        let q = x / block;
        let tail = q % self.ranks;
        let d = self.distance();
        (q / self.ranks + usize::from(d < tail)) * block + if d == tail { x % block } else { 0 }
    }

    fn inverse(self, x: usize, block: usize) -> usize {
        ((x / block) * self.ranks + self.distance()) * block + x % block
    }

    fn owner(self, block: usize) -> usize {
        let r = block % self.ranks;
        let wrap = self.ranks - self.source;
        if r < wrap { self.source + r } else { r - wrap }
    }

    /// Rank owning the global element, or `None` outside the interval.
    pub fn element_owner(self, global: usize) -> Option<usize> {
        (global < self.len).then(|| self.owner((self.offset + global) / self.block))
    }

    /// Number of elements owned by this rank.
    pub fn local_len(self) -> usize {
        self.local_element_prefix(self.len)
    }

    /// Number of local elements preceding a global boundary (including the end).
    pub fn local_element_prefix(self, global: usize) -> usize {
        assert!(global <= self.len);
        self.prefix(self.offset + global, self.block) - self.prefix(self.offset, self.block)
    }

    /// Convert a global element to its packed local index on this rank.
    pub fn local_element(self, global: usize) -> Option<usize> {
        (self.element_owner(global) == Some(self.rank)).then(|| self.local_element_prefix(global))
    }

    /// Convert a packed local element index to a global index.
    pub fn global_element(self, local: usize) -> Option<usize> {
        (local < self.local_len()).then(|| {
            self.inverse(self.prefix(self.offset, self.block) + local, self.block) - self.offset
        })
    }

    /// Number of visible global tiles, including partial tiles.
    pub fn tiles(self) -> usize {
        if self.is_empty() {
            0
        } else {
            (self.offset + self.len).div_ceil(self.tile) - self.offset / self.tile
        }
    }

    /// Number of local tiles preceding a global tile boundary (including the end).
    pub fn local_tile_prefix(self, global: usize) -> usize {
        assert!(global <= self.tiles());
        let start = self.offset / self.tile;
        let block = self.block / self.tile;
        self.prefix(start + global, block) - self.prefix(start, block)
    }

    /// Number of tiles owned by this rank.
    pub fn local_tiles(self) -> usize {
        self.local_tile_prefix(self.tiles())
    }

    /// Rank owning the global tile, or `None` outside the interval.
    pub fn tile_owner(self, global: usize) -> Option<usize> {
        (global < self.tiles())
            .then(|| self.owner((self.offset / self.tile + global) / (self.block / self.tile)))
    }

    /// Convert a global tile index to a local tile index on this rank.
    pub fn local_tile(self, global: usize) -> Option<usize> {
        (self.tile_owner(global) == Some(self.rank)).then(|| self.local_tile_prefix(global))
    }

    /// Convert a local tile index to a global tile index.
    pub fn global_tile(self, local: usize) -> Option<usize> {
        let start = self.offset / self.tile;
        let block = self.block / self.tile;
        (local < self.local_tiles())
            .then(|| self.inverse(self.prefix(start, block) + local, block) - start)
    }

    /// Visible global element range of a global tile.
    pub fn tile_range(self, tile: usize) -> Option<Range<usize>> {
        if tile >= self.tiles() {
            return None;
        }
        let base = (self.offset / self.tile + tile) * self.tile;
        Some(
            base.saturating_sub(self.offset)
                ..(base.saturating_add(self.tile) - self.offset).min(self.len),
        )
    }

    /// Global tile and element within that tile, relative to its visible start.
    pub fn split_element(self, global: usize) -> Option<(usize, usize)> {
        if global >= self.len {
            return None;
        }
        let tile = (self.offset + global) / self.tile - self.offset / self.tile;
        Some((tile, global - self.tile_range(tile)?.start))
    }

    /// Convert a global tile and in-tile element to a global element.
    pub fn join_element(self, tile: usize, in_tile: usize) -> Option<usize> {
        let range = self.tile_range(tile)?;
        (in_tile < range.len()).then(|| range.start + in_tile)
    }

    /// Restrict to a global range and rebase its indices to zero.
    ///
    /// # Panics
    /// Panics if the range is reversed or outside the axis.
    pub fn subaxis(self, range: Range<usize>) -> Self {
        assert!(range.start <= range.end && range.end <= self.len);
        Self {
            len: range.len(),
            offset: self.offset + range.start,
            ..self
        }
    }

    /// The same elements on the same ranks, cut into tiles of size `tile`,
    /// which must divide the block size.
    #[cfg(feature = "mpi")]
    pub(crate) fn retiled(self, tile: usize) -> Self {
        assert!(tile != 0 && self.block.is_multiple_of(tile));
        Self { tile, ..self }
    }

    pub(crate) fn replicated(self) -> Self {
        Self {
            ranks: 1,
            rank: 0,
            source: 0,
            ..self
        }
    }
}

/// A 2D distribution, built from independent row and column axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Distribution {
    /// Row axis.
    pub rows: Axis,
    /// Column axis.
    pub cols: Axis,
}

impl Distribution {
    /// Shape of the local column-major array.
    pub fn local_shape(self) -> (usize, usize) {
        (self.rows.local_len(), self.cols.local_len())
    }

    /// Rank coordinates owning a global element.
    pub fn owner(self, row: usize, col: usize) -> Option<(usize, usize)> {
        Some((self.rows.element_owner(row)?, self.cols.element_owner(col)?))
    }

    /// Restrict to a global rectangle and rebase its indices.
    pub fn submatrix(self, rows: Range<usize>, cols: Range<usize>) -> Self {
        Self {
            rows: self.rows.subaxis(rows),
            cols: self.cols.subaxis(cols),
        }
    }
}
