//! Rank-local tests; no MPI runtime is needed.

use dlinalg::{Axis, Distribution, Matrix, MatrixMut, Panel, PanelAxis};

#[test]
fn axis_matches_enumeration() {
    for ranks in 1..=3 {
        for rank in 0..ranks {
            for source in 0..ranks {
                for tile in 1..=3 {
                    for block in [tile, 2 * tile] {
                        for offset in 0..=2 * ranks * block {
                            for len in 0..=9 {
                                let axis = Axis::new(len, block, tile, ranks, rank, source, offset);
                                let mut elements = 0;
                                let mut tiles = 0;
                                let mut start = 0;
                                let mut local_tiles = 0;
                                for i in 0..len {
                                    let x = offset + i;
                                    let owner = (source + x / block) % ranks;
                                    let mine = owner == rank;
                                    if i == 0 || x % tile == 0 {
                                        start = i;
                                        assert_eq!(axis.tile_owner(tiles), Some(owner));
                                        assert_eq!(
                                            axis.tile_range(tiles),
                                            Some(i..len.min(i + tile - x % tile))
                                        );
                                        assert_eq!(axis.local_tile_prefix(tiles), local_tiles);
                                        assert_eq!(
                                            axis.local_tile(tiles),
                                            mine.then_some(local_tiles)
                                        );
                                        if mine {
                                            assert_eq!(axis.global_tile(local_tiles), Some(tiles));
                                            local_tiles += 1;
                                        }
                                        tiles += 1;
                                    }
                                    assert_eq!(axis.element_owner(i), Some(owner));
                                    assert_eq!(axis.local_element_prefix(i), elements);
                                    assert_eq!(axis.local_element(i), mine.then_some(elements));
                                    assert_eq!(axis.split_element(i), Some((tiles - 1, i - start)));
                                    assert_eq!(axis.join_element(tiles - 1, i - start), Some(i));
                                    if mine {
                                        assert_eq!(axis.global_element(elements), Some(i));
                                        elements += 1;
                                    }
                                }
                                assert_eq!(axis.tiles(), tiles);
                                assert_eq!(axis.local_tiles(), local_tiles);
                                assert_eq!(axis.local_len(), elements);
                                assert_eq!(axis.global_element(elements), None);
                                assert_eq!(axis.global_tile(local_tiles), None);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tiles_and_scalapack_round_trip() {
    for (pr, pc) in [(1, 1), (2, 2), (2, 3)] {
        for r in 0..pr {
            for c in 0..pc {
                for (m, n) in [(9, 7), (1, 1), (0, 5)] {
                    let dist = Distribution {
                        rows: Axis::new(m, 4, 2, pr, r, pr - 1, 3),
                        cols: Axis::new(n, 3, 3, pc, c, pc - 1, 4),
                    };
                    let (nr, nc) = dist.local_shape();
                    let ld = nr + 2;
                    let mut input = vec![-1.; ld * nc];
                    for j in 0..nc {
                        for i in 0..nr {
                            input[i + j * ld] = (1 + i + j * nr) as f64;
                        }
                    }
                    let mut matrix = Matrix::new(dist, 0.);
                    matrix.view_mut().copy_from_scalapack(&input, ld);
                    let mut output = vec![-1.; input.len()];
                    matrix.view_mut().copy_to_scalapack(&mut output, ld);
                    assert_eq!(output, input);

                    let tiles = MatrixMut::from_scalapack(dist, &mut output, ld).into_tiles();
                    assert_eq!(
                        tiles.len(),
                        dist.rows.local_tiles() * dist.cols.local_tiles()
                    );
                    // Hold all write guards simultaneously; incrementing exactly once
                    // verifies that every local element is covered, but no padding is.
                    let guards: Vec<_> = tiles.iter().map(|t| t.try_write().unwrap()).collect();
                    for mut tile in guards {
                        for j in 0..tile.ncols() {
                            for i in 0..tile.nrows() {
                                tile[(i, j)] += 1.;
                            }
                        }
                    }
                    drop(tiles);
                    for j in 0..nc {
                        for i in 0..ld {
                            let k = i + j * ld;
                            assert_eq!(output[k], input[k] + if i < nr { 1. } else { 0. });
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn submatrix_and_reusable_panels() {
    let dist = Distribution {
        rows: Axis::new(7, 2, 2, 2, 1, 0, 1),
        cols: Axis::new(9, 3, 3, 3, 2, 1, 2),
    };
    let mut matrix = Matrix::new(dist, 0.);
    let mut parent = matrix.view_mut();
    let mut sub = parent.submatrix_mut(2..6, 1..7);
    let mut nested = sub.submatrix_mut(0..3, 0..1);
    nested.local_mut().fill(8.);
    let local = parent.local();
    for j in 0..local.ncols() {
        for i in 0..local.nrows() {
            let row = dist.rows.global_element(i).unwrap();
            let col = dist.cols.global_element(j).unwrap();
            assert_eq!(
                local[(i, j)],
                if (2..5).contains(&row) && col == 1 {
                    8.
                } else {
                    0.
                }
            );
        }
    }

    for (dir, rows, cols, shape) in [
        (PanelAxis::Row, 0..1, 0..9, (1, dist.cols.local_len())),
        (PanelAxis::Column, 0..7, 0..1, (dist.rows.local_len(), 1)),
    ] {
        let mut panel = Panel::new(dist, dir);
        let mut first = panel.view_mut(rows.clone(), cols.clone(), 3);
        assert_eq!(first.distribution().local_shape(), shape);
        first.local_mut()[(0, 0)] = 12;
        let second = panel.view_mut(rows, cols, 9);
        assert_eq!(second.local()[(0, 0)], 12);
    }
}
