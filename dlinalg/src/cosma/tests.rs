use super::Split::{Parallel as P, Sequential as S};
use super::*;

// Captured from cosma::Strategy(m,n,k,P,limit,false,false,false) at the
// revision in cosma.rs, default minimum local dimension, no split prefix.
#[test]
fn upstream_schedules() {
    for (shape, ranks, active, expected) in [
        ([800; 3], 8, 8, vec![P(M, 2), P(N, 2), P(K, 2)]),
        ([1701, 901, 501], 6, 6, vec![P(M, 3), P(N, 2)]),
        ([400, 2000, 400], 5, 5, vec![P(N, 5)]),
        ([400, 400, 2000], 5, 5, vec![P(K, 5)]),
        (
            [1600; 3],
            64,
            64,
            vec![P(M, 2), P(N, 2), P(K, 4), P(M, 2), P(N, 2)],
        ),
        ([200; 3], 6, 1, vec![]),
    ] {
        let result = plan(shape, ranks, 99_999_999).unwrap();
        assert_eq!(result.steps, expected, "{shape:?}");
        assert_eq!(result.active, active);
        assert_eq!(plan(shape, ranks, result.peak), Ok(result));
    }
}

#[test]
fn tighter_budget_replans_before_communication() {
    let loose = plan([800; 3], 8, 1_440_000).unwrap();
    // 3 * 80k resident, 3 * (80k + 160k) staging, 3 * 160k scratch.
    assert_eq!(loose.peak, 1_440_000);
    assert_eq!(loose.traffic, 3 * 800 * 800);
    let tighter = plan([800; 3], 8, loose.peak - 1).unwrap();
    assert_eq!(tighter.steps[0], S(M, 2));
    // Same schedule as upstream at 410000 elements. Our limit includes
    // resident storage and scratch and uses the actual order of expansions.
    let tight = plan([800; 3], 8, 840_000).unwrap();
    assert_eq!(tight.steps, [S(M, 2), S(N, 2), P(K, 4), P(N, 2)]);
    // 240k resident + 240k staging + 80k each for C and A + 200k scratch.
    assert_eq!(tight.peak, 840_000);
    assert_eq!(tight.traffic, (3 + 2) * 800 * 800);
    assert_eq!(
        plan([200; 3], 6, 359_999),
        Err(PlanError::Budget {
            limit: 359_999,
            smallest_estimate: 360_000
        })
    );
}

#[test]
fn keeps_staging_after_sequential_split() {
    let shape = [1610, 3919, 6169];
    let steps = [S(K, 2), P(N, 2), P(K, 2), P(N, 2)];
    assert_eq!(estimate(shape, 8, &steps).0, 20_982_413);
}

#[test]
fn rejects_invalid_final_column_distribution() {
    assert_eq!(
        plan([442, 64_616, 495], 3651, u128::MAX),
        Err(PlanError::Invalid {
            local_n: 64616 / 323,
            local_k: 495 / 2,
            required_k: 323,
            required_n: 2,
        })
    );
}

#[test]
fn replans_before_rejecting_invalid_over_budget_candidate() {
    let result = plan([667, 435, 64_457], 1040, 472_750).unwrap();
    assert_eq!(result.steps, [S(K, 2), P(K, 161), P(M, 3), P(N, 2)]);
    assert_eq!(result.peak, 421_822);
}

#[test]
fn empty_and_extreme_inputs() {
    assert_eq!(plan([1; 3], 0, 0), Err(PlanError::NoRanks));
    for shape in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        assert_eq!(
            plan(shape, 6, 0),
            Ok(Plan {
                shape,
                steps: vec![],
                active: 0,
                peak: 0,
                traffic: 0
            })
        );
    }
    assert_eq!(plan([1; 3], 6, 9).unwrap().active, 1);
    let large = plan([u32::MAX; 3], 8, u128::MAX).unwrap();
    assert!(large.traffic > u128::from(u64::MAX));
    assert!(matches!(
        plan([u32::MAX; 3], 8, 0),
        Err(PlanError::Budget { .. })
    ));
}

#[test]
fn uneven_ownership() {
    let shape = [1701, 901, 501];
    let result = plan(shape, 6, u128::MAX).unwrap();
    let domain = shape.map(|x| 0..x);
    let (child, group) = result.steps[0].child(&domain, 0..6, 1);
    assert_eq!(child, [567..1134, 0..901, 0..501]);
    assert_eq!(
        result.steps[1].child(&child, group, 1),
        ([567..1134, 450..901, 0..501], 3..4)
    );

    // Enumerate a small recursive tree, counting each (m,n,k) exactly once.
    let steps = [S(K, 2), P(M, 3), P(N, 2), P(K, 2)];
    let mut nodes = vec![([0..7, 0..5, 0..9], 0..12)];
    for step in steps {
        let (S(_, parts) | P(_, parts)) = step;
        nodes = nodes
            .into_iter()
            .flat_map(|(domain, group)| {
                (0..parts).map(move |i| step.child(&domain, group.clone(), i))
            })
            .collect();
    }
    let mut seen = [[[0; 9]; 5]; 7];
    let mut visits = [0; 12];
    for ([m, n, k], group) in nodes {
        assert_eq!(group.len(), 1);
        visits[group.start as usize] += 1;
        for i in m {
            for j in n.clone() {
                for l in k.clone() {
                    seen[i as usize][j as usize][l as usize] += 1;
                }
            }
        }
    }
    assert_eq!(seen, [[[1; 9]; 5]; 7]);
    assert_eq!(visits, [2; 12]);
}

#[test]
fn uneven_peak_rounds_each_buffer_up() {
    let shape = [1701, 901, 501];
    let plan = plan(shape, 6, u128::MAX).unwrap();
    // Three m groups of two ranks, then two uneven n halves per group.
    let base =
        (1701u128 * 501).div_ceil(6) + (901u128 * 501).div_ceil(6) + (1701u128 * 901).div_ceil(6);
    let expanded_b = (901u128 * 501).div_ceil(2);
    let expanded_a = 567 * 501;
    let scratch = 567 * 501 + 451 * 501 + 567 * 451;
    assert_eq!(plan.peak, 2 * base + expanded_b + expanded_a + scratch);
    assert_eq!(plan.traffic, 2 * 901 * 501 + 1701 * 501);
}

#[test]
fn sequential_k_repeats_reductions() {
    let shape = [401, 401, 3201];
    let loose = plan(shape, 4, u128::MAX).unwrap();
    assert_eq!(loose.steps, [P(K, 4)]);
    let tight = plan(shape, 4, loose.peak - 1).unwrap();
    assert_eq!(tight.steps, [S(K, 2), P(K, 4)]);
    assert_eq!(tight.traffic, 2 * loose.traffic);
    assert!(tight.peak < loose.peak);
}
