use std::collections::HashSet;

use colmat::{MatMut, c64};

use super::{blocks, kernels, parts, steps, sweeps};

/// Every reflector lies in one block, and blocks which share rows are applied
/// in the reverse order of `Q = H_{0,0} H_{0,1} .. H_{1,0} ..`.
#[test]
fn blocks_cover_the_reflectors_in_order() {
    for complex in [false, true] {
        for band in 1..5 {
            for n in 0..20 {
                // Reflectors in order of application.
                let mut applied: Vec<(usize, usize)> = Vec::new();
                for (_, block) in blocks(n, band, complex) {
                    let first = block.group * band;
                    for sweep in (first..first + block.k).rev() {
                        applied.push((sweep, block.step));
                    }
                }
                let expected: HashSet<_> = (0..sweeps(n, complex))
                    .flat_map(|s| (0..steps(n, band, s)).map(move |k| (s, k)))
                    .collect();
                assert_eq!(applied.len(), expected.len());
                assert_eq!(applied.iter().copied().collect::<HashSet<_>>(), expected);
                let rows = |(s, k): (usize, usize)| {
                    let start = s + 1 + k * band;
                    start..n.min(start + band)
                };
                for (i, &a) in applied.iter().enumerate() {
                    for &b in &applied[i + 1..] {
                        let (ra, rb) = (rows(a), rows(b));
                        let disjoint = ra.end <= rb.start || rb.end <= ra.start;
                        assert!(disjoint || a > b, "n={n} band={band}: {a:?} before {b:?}");
                    }
                }
            }
        }
    }
}

/// The epoch scan probes candidate blocks linearly in `n` at band width one.
#[test]
fn band_one_epoch_scan_is_linear() {
    for complex in [false, true] {
        let mut previous = None;
        for n in [64, 128, 256, 512, 1024] {
            let mut probes = 0;
            super::blocks_with_probes(n, 1, complex, &mut probes);
            assert!(
                probes <= 3 * n,
                "band 1, complex={complex}, n={n}: {probes} probes"
            );
            if let Some((last_n, last)) = previous {
                // Doubling n at most doubles a linear scan; a quadratic one
                // would quadruple it.
                assert!(
                    probes <= 3 * last,
                    "band 1, complex={complex}: {last} probes at n={last_n}, {probes} at n={n}"
                );
            }
            previous = Some((n, probes));
        }
    }
}

/// The blocks of an epoch change disjoint tiles, and a block changes the rows
/// of its reflectors.
#[test]
fn parts_match_the_reflectors() {
    for band in 1..5 {
        for n in 0..20 {
            let mut seen = HashSet::new();
            for (epoch, block) in blocks(n, band, true) {
                let mut changed = Vec::new();
                let mut row = 0;
                for (tile, part) in parts(n, band, block) {
                    assert!(seen.insert((epoch, tile)));
                    assert!(part.offset + part.rows <= band.min(n - tile * band));
                    assert_eq!(part.first, row);
                    row += part.rows;
                    changed.extend((tile * band + part.offset..).take(part.rows));
                }
                let first = block.tile() * band + 1;
                let last = (first + block.k - 1 + band).min(n);
                assert_eq!(changed, (first..last).collect::<Vec<_>>());
            }
        }
    }
}

/// Splitting a block into groups of any size, and its rows at any place, gives
/// the product of the single reflectors.
#[test]
fn groups_apply_the_same_reflectors() {
    let value = |i: usize, j: usize| {
        let x = ((i * 37 + j * 101 + 5) % 97) as f64 / 97.0 - 0.5;
        let y = ((i * 53 + j * 29 + 11) % 89) as f64 / 89.0 - 0.5;
        c64::new(x, y)
    };
    let cols = 3;
    // The last reflectors are cut at the end of the matrix in the second case.
    for (band, k, rows) in [(5, 5, 9), (5, 4, 6), (1, 1, 1), (4, 2, 5)] {
        let mut stored = Vec::new();
        for j in 0..k {
            let len = band.min(rows - j);
            let mut v: Vec<c64> = (0..band)
                .map(|i| if i < len { value(i, j) } else { c64::ZERO })
                .collect();
            let squares: f64 = 1.0 + v[1..].iter().map(|x| x.norm_sqr()).sum::<f64>();
            // Unitary for |1 - tau |v|^2| = 1.
            let phase = c64::new(0.6, 0.8);
            v[0] = (c64::ONE + phase) / squares;
            stored.extend(v);
        }
        let e: Vec<c64> = (0..rows * cols).map(|i| value(i, 7)).collect();
        let mut expected = e.clone();
        for j in (0..k).rev() {
            let len = band.min(rows - j);
            let v: Vec<c64> = std::iter::once(c64::ONE)
                .chain(stored[j * band + 1..j * band + len].iter().copied())
                .collect();
            for column in expected.chunks_exact_mut(rows) {
                let dot: c64 = v.iter().zip(&column[j..]).map(|(v, x)| v.conj() * x).sum();
                for (x, v) in column[j..].iter_mut().zip(&v) {
                    *x -= stored[j * band] * v * dot;
                }
            }
        }
        for group in 1..=k + 1 {
            for top in 0..=rows {
                let mut factors = kernels::Factors::default();
                factors.set(&stored, band, rows, k, group);
                let mut out = e.clone();
                let (upper, lower) =
                    MatMut::from_column_major_slice_mut(&mut out, rows, cols).split_at_row_mut(top);
                kernels::apply(&factors, &mut [(0, upper), (top, lower)]);
                for (x, y) in out.iter().zip(&expected) {
                    let error = (x - y).norm();
                    assert!(error < 1e-14, "band={band} group={group}: {error}");
                }
            }
        }
    }
}
