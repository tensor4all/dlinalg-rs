use super::*;
use crate::cosma::{
    Split::{Parallel as P, Sequential as S},
    plan,
};

#[test]
fn nested_copy_splits_partition_columns_inside_out() {
    // Rank digits (outer m, k, inner m). For rank 5 these are (1,0,1).
    // B owns k rows 0..5. Inner m divides 0..13 to 6..13, then outer
    // m takes the second half of that. Flattening the digits gives a
    // different assignment for ranks 1 and 4.
    let plan = Plan {
        shape: [17, 13, 11],
        steps: vec![P(M, 2), P(K, 2), P(M, 2)],
        active: 8,
        peak: 0,
        traffic: 0,
    };
    for (rank, cols) in [(0, 0..3), (1, 6..9), (4, 3..6), (5, 9..13)] {
        assert_eq!(
            plan.layout(Operand::B, rank).buckets().next(),
            Some(Bucket {
                rows: 0..5,
                cols,
                offset: 0
            })
        );
    }
    // Both m splits partition A and C rows. C columns are shared across k.
    assert_eq!(
        plan.layout(Operand::A, 5).buckets().next(),
        Some(Bucket {
            rows: 12..17,
            cols: 0..5,
            offset: 0
        })
    );
    assert_eq!(
        plan.layout(Operand::C, 5).buckets().next(),
        Some(Bucket {
            rows: 12..17,
            cols: 0..6,
            offset: 0
        })
    );
}

#[test]
fn planner_sequential_buckets_and_offsets() {
    let plan = plan([800; 3], 8, 840_000).unwrap();
    assert_eq!(plan.steps, [S(M, 2), S(N, 2), P(K, 4), P(N, 2)]);
    // A is reused over sequential n and stored in halves over parallel n.
    assert_eq!(
        plan.layout(Operand::A, 5).buckets().collect::<Vec<_>>(),
        [
            Bucket {
                rows: 0..400,
                cols: 500..600,
                offset: 0
            },
            Bucket {
                rows: 400..800,
                cols: 500..600,
                offset: 40_000
            },
        ]
    );
    assert_eq!(plan.layout(Operand::B, 5).buckets().count(), 2);
    assert_eq!(plan.layout(Operand::C, 5).buckets().count(), 4);
    assert_eq!(plan.layout(Operand::C, 5).len(), 80_000);
}

fn grid(rows: usize, cols: usize, nr: usize, nc: usize) -> Vec<Distribution> {
    (0..nr * nc)
        .map(|rank| Distribution {
            rows: Axis::new(rows, 6, 3, nr, rank / nc, nr - 1, 5),
            cols: Axis::new(cols, 4, 2, nc, rank % nc, nc - 1, 3),
        })
        .collect()
}

fn round_trip(plan: &Plan, op: Operand, rows: usize, cols: usize, nr: usize, nc: usize) {
    let layouts: Vec<_> = (0..nr * nc).map(|p| plan.layout(op, p as u32)).collect();
    let mut buffers: Vec<_> = layouts.iter().map(|layout| vec![0; layout.len()]).collect();
    let value = |i, j| 1 + i + j * rows;
    let distributions = grid(rows, cols, nr, nc);
    let mut transferred = 0;
    for &dist in &distributions {
        let (h, w) = dist.local_shape();
        let ld = h + 3;
        let mut data = vec![usize::MAX; ld * w];
        for j in 0..w {
            for i in 0..h {
                data[i + j * ld] = value(
                    dist.rows.global_element(i).unwrap(),
                    dist.cols.global_element(j).unwrap(),
                );
            }
        }
        let source = MatrixMut::from_scalapack(dist, &mut data, ld);
        for (layout, buffer) in layouts.iter().zip(&mut buffers) {
            layout.runs(dist, |span, _, packed| {
                assert_eq!(span.len(), packed.len());
                transferred += span.len();
            });
            layout.pack(&source, buffer);
        }
    }

    assert_eq!(transferred, rows * cols);

    // Check the intermediate storage independently. Mutually inverse but
    // wrong permutations would otherwise pass a round trip.
    let mut seen = vec![false; rows * cols];
    for (layout, buffer) in layouts.iter().zip(&buffers) {
        let mut cursor = 0;
        for bucket in layout.buckets() {
            assert_eq!(cursor, bucket.offset);
            for j in bucket.cols {
                for i in bucket.rows.clone() {
                    assert_eq!(buffer[cursor], value(i, j));
                    assert!(!std::mem::replace(&mut seen[value(i, j) - 1], true));
                    cursor += 1;
                }
            }
        }
        assert_eq!(cursor, buffer.len());
    }
    assert!(seen.into_iter().all(|x| x));

    for dist in distributions {
        let (h, w) = dist.local_shape();
        let ld = h + 2;
        let mut data = vec![0; ld * w];
        let mut target = MatrixMut::from_scalapack(dist, &mut data, ld);
        for (layout, buffer) in layouts.iter().zip(&buffers) {
            layout.unpack(buffer, &mut target);
        }
        for j in 0..w {
            for i in 0..h {
                assert_eq!(
                    data[i + j * ld],
                    value(
                        dist.rows.global_element(i).unwrap(),
                        dist.cols.global_element(j).unwrap()
                    )
                );
            }
            assert_eq!(&data[j * ld + h..(j + 1) * ld], &[0, 0]);
        }
    }
}

#[test]
fn clipped_tiles_across_sequential_and_parallel_splits() {
    let plan = Plan {
        shape: [17, 23, 13],
        steps: vec![S(M, 2), S(N, 2), S(K, 2), P(M, 3), P(N, 2)],
        active: 6,
        peak: 0,
        traffic: 0,
    };
    round_trip(&plan, Operand::A, 17, 13, 2, 3);
    round_trip(&plan, Operand::B, 13, 23, 2, 3);
    round_trip(&plan, Operand::C, 17, 23, 2, 3);
}

#[test]
fn uneven_real_plan_and_inactive_ranks() {
    let uneven = plan([403, 607, 9], 6, u128::MAX).unwrap();
    assert_eq!(uneven.active, 6);
    round_trip(&uneven, Operand::C, 403, 607, 2, 3);
    // A schedule can use fewer ranks than the grid, yet the inactive
    // ranks still own input tiles and receive the corresponding output.
    let partial = plan([401, 403, 9], 6, u128::MAX).unwrap();
    assert_eq!(partial.active, 4);
    round_trip(&partial, Operand::A, 401, 9, 2, 3);
    round_trip(&partial, Operand::B, 9, 403, 2, 3);
    for (nr, nc) in [(1, 1), (2, 2), (2, 3)] {
        let tiny = plan([1, 2, 1], (nr * nc) as u32, u128::MAX).unwrap();
        assert_eq!(tiny.active, 1);
        assert_eq!(tiny.layout(Operand::A, 1).len(), 0);
        round_trip(&tiny, Operand::C, 1, 2, nr, nc);
    }
    let empty = plan([17, 23, 0], 6, 0).unwrap();
    assert_eq!(empty.layout(Operand::C, 0).len(), 0);
}
