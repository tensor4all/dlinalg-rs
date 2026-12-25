use super::{Plan, System};

const EPS: f64 = f64::EPSILON;

/// A seeded value in `[-0.5, 0.5)`.
fn random(i: usize, salt: u64) -> f64 {
    let mut x = i as u64 ^ salt << 32 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

fn system(values: Vec<f64>) -> System<f64> {
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    System { values, order }
}

/// Owners of columns dealt in blocks of two.
fn owners(n: usize, ranks: usize) -> Vec<usize> {
    (0..n).map(|j| j / 2 % ranks).collect()
}

/// Check the invariants of a plan and that it reproduces the matrix
/// `diag(d) + |rho| z z^T` after its rotations.
fn check(rho: f64, upper: &[f64], lower: &[f64], z: &[f64]) -> Plan<f64> {
    let (split, n) = (upper.len(), z.len());
    let (upper, lower) = (system(upper.to_vec()), system(lower.to_vec()));
    let ranks = 3;
    let owners = owners(n, ranks);
    let plans: Vec<_> = (0..ranks)
        .map(|r| Plan::new(rho, &upper, &lower, z.to_vec(), &owners, ranks, r))
        .collect();
    let plan = plans[0].clone();
    assert_eq!(plans.iter().map(|p| p.local_kept).sum::<usize>(), plan.kept);

    // Columns stay on their rank; each index map is a permutation.
    for (j, &from) in plan.arrangement.iter().enumerate() {
        assert_eq!(owners[j], owners[from]);
    }
    for map in [&plan.arrangement, &plan.row_pole, &plan.column_root] {
        let mut sorted = map.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    }
    // The conditions of the root solver.
    let (poles, deflated) = plan.poles.split_at(plan.kept);
    assert!(poles.windows(2).all(|x| x[0] < x[1]), "{poles:?}");
    assert!(deflated.windows(2).all(|x| x[0] <= x[1]));
    assert!(plan.weights.iter().all(|&x| x != 0.0));
    assert!(plan.kept == 0 || plan.rho > 0.0);

    // G A G^T with the rotations G, against the deflated problem.
    let d = [&upper.values[..], &lower.values[..]].concat();
    let sign = |j: usize| if j < split && rho < 0.0 { -1.0 } else { 1.0 };
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = rho.abs() * sign(i) * z[i] * sign(j) * z[j];
        }
        a[i][i] += d[i];
    }
    for r in &plan.rotations {
        for row in &mut a {
            let (x, y) = (row[r.x], row[r.y]);
            (row[r.x], row[r.y]) = (r.c * x + r.s * y, r.c * y - r.s * x);
        }
        let (x, y) = (a[r.x].clone(), a[r.y].clone());
        a[r.x] = x.iter().zip(&y).map(|(x, y)| r.c * x + r.s * y).collect();
        a[r.y] = x.iter().zip(&y).map(|(x, y)| r.c * y - r.s * x).collect();
    }
    for (i, &p) in plan.row_pole.iter().enumerate() {
        for (j, &q) in plan.row_pole.iter().enumerate() {
            let mut expected = if p == q { plan.poles[p] } else { 0.0 };
            if p < plan.kept && q < plan.kept {
                expected += plan.rho * plan.weights[p] * plan.weights[q];
            }
            let found = a[plan.arrangement[i]][plan.arrangement[j]];
            let error = (found - expected).abs();
            assert!(error <= 100.0 * n as f64 * EPS, "({i}, {j}): {error:e}");
        }
    }

    // Columns outside the ranges of the product have no nonzero rows there.
    let mut halves: Vec<_> = (0..n).map(|j| (j < split, j >= split)).collect();
    for r in &plan.rotations {
        let (x, y) = (halves[r.x], halves[r.y]);
        halves[r.x] = (x.0 || y.0, x.1 || y.1);
    }
    for j in (0..n).filter(|&j| plan.row_pole[j] < plan.kept) {
        let (upper, lower) = halves[plan.arrangement[j]];
        assert!(!upper || j < plan.dense_end);
        assert!(!lower || (plan.first_not_upper..plan.kept_end).contains(&j));
    }
    plan
}

/// The two rows at the cut, each of norm one.
fn rows(split: usize, n: usize, salt: u64) -> Vec<f64> {
    let mut z: Vec<_> = (0..n).map(|j| random(j, salt)).collect();
    let (a, b) = z.split_at_mut(split);
    for half in [a, b] {
        let norm = half.iter().map(|x| x * x).sum::<f64>().sqrt();
        half.iter_mut().for_each(|x| *x /= norm);
    }
    z
}

#[test]
fn random_problems_keep_everything() {
    for (salt, rho) in [(1, 0.7), (2, -0.7)] {
        let d: Vec<_> = (0..13).map(|j| random(j, salt + 10)).collect();
        let plan = check(rho, &d[..7], &d[7..], &rows(7, 13, salt));
        assert_eq!((plan.kept, plan.rotations.len()), (13, 0));
    }
}

#[test]
fn equal_values_are_rotated_away() {
    // The halves share all values, so that every pair mixes both of them.
    let d: Vec<_> = (0..6).map(|j| random(j, 3)).collect();
    let plan = check(-0.3, &d, &d, &rows(6, 12, 4));
    assert_eq!((plan.kept, plan.rotations.len()), (6, 6));
    // A run of equal values leaves one.
    let plan = check(0.3, &[1.0; 5], &[1.0; 6], &rows(5, 11, 5));
    assert_eq!((plan.kept, plan.rotations.len()), (1, 10));
}

/// Weights of about `small` except for the entry `large` of each half.
fn small_rows(split: usize, n: usize, large: [usize; 2], small: f64) -> Vec<f64> {
    let mut z = vec![small; n];
    z[large[0]] = 1.0;
    z[split + large[1]] = 1.0;
    let (a, b) = z.split_at_mut(split);
    for half in [a, b] {
        let norm = half.iter().map(|x| x * x).sum::<f64>().sqrt();
        half.iter_mut().for_each(|x| *x /= norm);
    }
    z
}

/// Many rotations which hardly change a pole must not add up their rounding.
#[test]
fn runs_of_equal_values_do_not_drift() {
    // With 1.3, 12 and 4.0 the drift once left two poles in the wrong order.
    for value in [1.0, -1.0, 0.3, 0.7, 1.3, 1.9] {
        for (half, factor) in [(12, 1.0), (12, 4.0), (40, 2.0), (40, 16.0)] {
            for large in [[0, half - 1], [0, 0], [half - 1, 0]] {
                let z = small_rows(half, 2 * half, large, factor * EPS.sqrt());
                let plan = check(0.5, &vec![value; half], &vec![value; half], &z);
                assert_eq!((plan.kept, plan.rotations.len()), (1, 2 * half - 1));
                assert!(plan.poles.iter().all(|&x| x == value), "{:?}", plan.poles);
            }
        }
    }
}

/// The same with values a few units in the last place apart, and with another
/// run which has to stay above the first one.
#[test]
fn runs_of_nearly_equal_values_stay_in_order() {
    for half in [12, 40] {
        for step in [0.0, EPS, 8.0 * EPS, 40.0 * EPS] {
            for large in [[0, half - 1], [half - 1, 0], [half / 2, half / 2]] {
                let values: Vec<_> = (0..half)
                    .map(|j| {
                        let run = if j < half / 2 { 0.7 } else { 0.7 + 1e-7 };
                        run + j as f64 * step
                    })
                    .collect();
                let z = small_rows(half, 2 * half, large, EPS.sqrt());
                let plan = check(0.5, &values, &values, &z);
                let range = values[0]..=values[half - 1];
                assert!(plan.poles.iter().all(|x| range.contains(x)));
            }
        }
    }
}

/// Deflation compares with the problem at hand, not with the unit rows.
#[test]
fn small_problems_are_not_deflated() {
    for scale in [1e-14, 1e-30, 1e-150] {
        let d: Vec<_> = (0..13).map(|j| scale * random(j, 11)).collect();
        let plan = check(0.7 * scale, &d[..7], &d[7..], &rows(7, 13, 1));
        assert_eq!((plan.kept, plan.rotations.len()), (13, 0));
    }
}

#[test]
fn negligible_entries_are_deflated() {
    let d = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    // Every subset of negligible entries which leaves the rows nonzero,
    // including the last entries in ascending order.
    for zeros in 0..64_usize {
        if zeros % 8 == 7 || zeros / 8 == 7 {
            continue;
        }
        let mut z = rows(3, 6, 6);
        for (j, x) in z.iter_mut().enumerate() {
            if zeros >> j & 1 == 1 {
                *x = if j % 2 == 0 { 0.0 } else { 1e-18 };
            }
        }
        let plan = check(0.5, &d[..3], &d[3..], &z);
        assert_eq!(plan.kept, 6 - zeros.count_ones() as usize, "{zeros:b}");
    }
}

#[test]
fn negligible_coupling_deflates_everything() {
    for rho in [0.0, 1e-17, -1e-17] {
        let plan = check(rho, &[1.0, 1.0], &[1.0, 0.5, 0.7], &rows(2, 5, 7));
        assert_eq!((plan.kept, plan.kept_end, plan.dense_end), (0, 0, 0));
        let system = plan.system(vec![0.0; 5]);
        let sorted: Vec<_> = system.order.iter().map(|&j| system.values[j]).collect();
        assert_eq!(sorted, [0.5, 0.7, 1.0, 1.0, 1.0]);
    }
}

#[test]
fn roots_and_deflated_values_are_merged() {
    let z = {
        let mut z = rows(3, 6, 8);
        z[1] = 0.0;
        z
    };
    let plan = check(0.5, &[0.1, 0.35, 0.3], &[0.0, 0.2, 0.4], &z);
    assert_eq!(plan.kept, 5);
    // Roots lie between the poles; take the poles moved up a little.
    let roots = plan
        .column_root
        .iter()
        .map(|&r| {
            if r < 5 {
                plan.poles[r] + 0.01
            } else {
                f64::NAN
            }
        })
        .collect();
    let system = plan.system(roots);
    let sorted: Vec<_> = system.order.iter().map(|&j| system.values[j]).collect();
    assert!(sorted.windows(2).all(|x| x[0] <= x[1]), "{sorted:?}");
    assert!(sorted.contains(&0.35));
}
