// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from DLA-Future include/dlaf/communication/broadcast_panel.h at 09fe442.

use crate::{
    Axis, PanelAxis, Tile,
    mpi::{Communicator, Pipelines, Scalar},
};
use dlinalg_flow::{Chain, Data, Flow, Use};

fn tile_broadcast<'env, T: Scalar + Send + Sync + 'env>(
    flow: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    root: i32,
    source: &Data<Tile<'env, T>>,
    destination: Option<&Data<Tile<'env, T>>>,
) {
    let input = source.clone();
    let output = destination.cloned();
    let access = [
        destination.map_or_else(|| source.read(), |d| d.write()),
        source.read(),
    ];
    let accesses = if destination.is_some_and(|d| !std::ptr::eq(source, d)) {
        &access[..]
    } else {
        &access[..1]
    };
    flow.comm(
        chain,
        Use::Exclusive,
        accesses,
        move |comm, ctx| {
            let tile = ctx.read(&input);
            let tile = tile.try_read().expect("unlocked panel tile");
            let mut packed = Vec::with_capacity(tile.nrows() * tile.ncols());
            for j in 0..tile.ncols() {
                for i in 0..tile.nrows() {
                    packed.push(tile[(i, j)]);
                }
            }
            comm.broadcast(root, packed)
        },
        move |request, ctx| {
            if let Some(output) = output {
                let packed = request.into_buffer();
                let tile = ctx.write(&output);
                let mut tile = tile.try_write().expect("unlocked panel tile");
                assert_eq!(packed.len(), tile.nrows() * tile.ncols());
                for j in 0..tile.ncols() {
                    for i in 0..tile.nrows() {
                        tile[(i, j)] = packed[j * tile.nrows() + i];
                    }
                }
            }
        },
    );
}

fn chains<'a, 'mpi>(
    p: &'a Pipelines<'mpi>,
    index: usize,
    axis: PanelAxis,
) -> (&'a Chain<Communicator<'mpi>>, &'a Chain<Communicator<'mpi>>) {
    match axis {
        PanelAxis::Column => (&p.row[index], &p.col[index]),
        PanelAxis::Row => (&p.col[index], &p.row[index]),
    }
}

/// Broadcast a panel across its short grid dimension. `root` and `rank` are
/// coordinates on that dimension. Supply the local panel tiles in increasing
/// long-axis order, e.g. from a registered `Panel::view_mut().into_tiles()`.
/// The root's tiles are read; other ranks' tiles are overwritten.
///
/// # Panics
/// Panics for an out-of-range pipeline or handles from a different Flow.
pub fn broadcast_panel<'env, T: Scalar + Send + Sync + 'env>(
    flow: &mut Flow<'_, 'env>,
    pipelines: &Pipelines<'env>,
    pipeline: usize,
    axis: PanelAxis,
    root: i32,
    rank: i32,
    tiles: &[Data<Tile<'env, T>>],
) {
    let (chain, _) = chains(pipelines, pipeline, axis);
    for tile in tiles {
        tile_broadcast(flow, chain, root, tile, (rank != root).then_some(tile));
    }
}

/// Broadcast a panel and route its tiles to the opposite grid dimension via
/// the owners of the corresponding diagonal tiles. Only tile coordinates are
/// transposed: destination tiles must have the **same element shape** as the
/// source tiles, not transposed element shapes.
///
/// `long` and `mirror` are the source and opposite distribution axes over the
/// same diagonal interval (same visible tile partition); `tiles` and `mirrored`
/// are in their respective local tile orders. Use a `None` entry on each diagonal
/// owner to reuse the original tile there (no copy), and `Some` elsewhere.
/// `rank` and `root` refer to the short dimension as in [`broadcast_panel`].
///
/// # Panics
/// Panics if counts are inconsistent, the pipeline is out of range, a receive
/// tile is missing, or handles are from a different Flow.
#[allow(clippy::too_many_arguments)]
pub fn broadcast_panel_transposed<'env, T: Scalar + Send + Sync + 'env>(
    flow: &mut Flow<'_, 'env>,
    pipelines: &Pipelines<'env>,
    pipeline: usize,
    axis: PanelAxis,
    root: i32,
    rank: i32,
    long: Axis,
    mirror: Axis,
    tiles: &[Data<Tile<'env, T>>],
    mirrored: &[Option<Data<Tile<'env, T>>>],
) {
    assert_eq!(long.tiles(), mirror.tiles());
    assert_eq!(tiles.len(), long.local_tiles());
    assert_eq!(mirrored.len(), mirror.local_tiles());
    broadcast_panel(flow, pipelines, pipeline, axis, root, rank, tiles);
    let (_, chain) = chains(pipelines, pipeline, axis);
    for (local, target) in mirrored.iter().enumerate() {
        let global = mirror.global_tile(local).expect("local mirror tile");
        let diagonal = long.tile_owner(global).expect("diagonal owner") as i32;
        if let Some(index) = long.local_tile(global) {
            assert!(target.is_none(), "diagonal owner reuses its source tile");
            tile_broadcast(flow, chain, diagonal, &tiles[index], None);
        } else {
            let target = target.as_ref().expect("missing mirror receive tile");
            tile_broadcast(flow, chain, diagonal, target, Some(target));
        }
    }
}
