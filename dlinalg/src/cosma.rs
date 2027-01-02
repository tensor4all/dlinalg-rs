// Derived from COSMA v2.8.4, 2df0432ce9b2863c556bb634f7b2c7d1f5b6fc1e,
// src/cosma/{strategy,math_utils,interval}.cpp. See cosma/LICENSE.
// Copyright (c) 2018, ETH Zürich.
// Copyright (c) 2021, Advanced Micro Devices, Inc.
// Copyright (c) 2018-2022, ETH Zürich.
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

//! CPU GEMM planning and initial layout mapping. All sizes and traffic count scalar elements.
//! See docs/design/cosma.md for the buffer and redistribution assumptions.

use std::ops::Range;

pub(crate) mod layout;

#[cfg(test)]
mod tests;

type Shape = [u32; 3];
const M: usize = 0;
const N: usize = 1;
const K: usize = 2;
// COSMA's default minimum local dimension, independent of the environment.
const MIN_LOCAL: u32 = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Split {
    Sequential(usize, u32),
    Parallel(usize, u32),
}

fn interval(range: &Range<u32>, parts: u32, i: u32) -> Range<u32> {
    let edge = |j: u32| {
        range.start + (u64::from(range.end - range.start) * u64::from(j) / u64::from(parts)) as u32
    };
    edge(i)..edge(i + 1)
}

impl Split {
    /// Child domain and contiguous rank group. Sequential children reuse all ranks.
    pub(crate) fn child(
        self,
        domain: &[Range<u32>; 3],
        ranks: Range<u32>,
        i: u32,
    ) -> ([Range<u32>; 3], Range<u32>) {
        let (axis, parts) = match self {
            Self::Sequential(d, p) | Self::Parallel(d, p) => (d, p),
        };
        assert!(i < parts);
        let mut child = domain.clone();
        child[axis] = interval(&domain[axis], parts, i);
        let group = match self {
            Self::Sequential(..) => ranks,
            Self::Parallel(..) => interval(&ranks, parts, i),
        };
        (child, group)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    shape: Shape,
    pub(crate) steps: Vec<Split>,
    /// Ranks 0..active participate. Empty products have no multiplication work.
    pub(crate) active: u32,
    pub(crate) peak: u128,
    pub(crate) traffic: u128,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PlanError {
    NoRanks,
    Invalid {
        local_n: u32,
        local_k: u32,
        required_k: u32,
        required_n: u32,
    },
    Budget {
        limit: u128,
        smallest_estimate: u128,
    },
}

pub(crate) fn plan(shape: Shape, ranks: u32, limit: u128) -> Result<Plan, PlanError> {
    if ranks == 0 {
        return Err(PlanError::NoRanks);
    }
    if shape.contains(&0) {
        // Any beta scaling for k=0 belongs to the caller.
        return Ok(Plan {
            shape,
            steps: vec![],
            active: 0,
            peak: 0,
            traffic: 0,
        });
    }
    let mut sequential = [1; 3];
    let mut local = shape;
    let mut smallest_estimate = u128::MAX;
    loop {
        let parallel = balanced(local, ranks);
        let active = parallel.iter().product();
        let mut steps = Vec::new();
        for (axis, parts) in sequential.into_iter().enumerate() {
            if parts > 1 {
                steps.push(Split::Sequential(axis, parts));
            }
        }
        parallel_steps(local, parallel, &mut steps);
        let (peak, traffic) = estimate(shape, active, &steps);
        if peak <= limit {
            if let Some(error) = validity(shape, &steps) {
                return Err(error);
            }
            return Ok(Plan {
                shape,
                steps,
                active,
                peak,
                traffic,
            });
        }
        smallest_estimate = smallest_estimate.min(peak);
        let axis = longest(local);
        if local[axis] / 2 < MIN_LOCAL {
            return Err(PlanError::Budget {
                limit,
                smallest_estimate,
            });
        }
        sequential[axis] *= 2;
        local[axis] /= 2;
    }
}

fn validity(shape: Shape, steps: &[Split]) -> Option<PlanError> {
    let mut local = shape;
    let mut required_k = 1;
    let mut required_n_m = 1;
    let mut required_n_k = 1;
    for &step in steps {
        let (axis, parts) = match step {
            Split::Sequential(axis, parts) => (axis, parts),
            Split::Parallel(axis, parts) => {
                match axis {
                    // A is replicated by parallel n splits.
                    N => required_k *= parts,
                    // B is replicated by parallel m splits, and C by k splits.
                    M => required_n_m *= parts,
                    K => required_n_k *= parts,
                    _ => unreachable!(),
                }
                (axis, parts)
            }
        };
        local[axis] /= parts;
    }
    let required_n = required_n_m.max(required_n_k);
    if local[K] < required_k || local[N] < required_n {
        Some(PlanError::Invalid {
            local_n: local[N],
            local_k: local[K],
            required_k,
            required_n,
        })
    } else {
        None
    }
}

// Stable tie order m, n, k.
fn longest([m, n, k]: Shape) -> usize {
    if m >= n.max(k) {
        M
    } else if n >= k {
        N
    } else {
        K
    }
}

fn divisors(p: u32) -> Vec<u32> {
    let mut result = Vec::new();
    for i in 1..=p.isqrt() {
        if p.is_multiple_of(i) {
            result.push(i);
            if i != p / i {
                result.push(p / i);
            }
        }
    }
    result.sort_unstable();
    result
}

// Avoid platform-dependent cbrt rounding near ties. The sum of three
// absolute distances to integer sides has slope ±1 or ±3, so its floor
// changes only at multiples of 1/3. Represent each open third by its
// midpoint, keeping exact boundaries. All cubes fit in 102 bits.
fn target_sixths(shape: Shape, ranks: u32) -> u64 {
    let volume = shape.map(u128::from).into_iter().product::<u128>() * 27;
    let scaled = volume / u128::from(ranks);
    let mut low = 0u64;
    let mut high = 3 * u64::from(u32::MAX) + 1;
    while high - low > 1 {
        let mid = (low + high) / 2;
        if u128::from(mid).pow(3) <= scaled {
            low = mid;
        } else {
            high = mid;
        }
    }
    2 * low + u64::from(u128::from(low).pow(3) * u128::from(ranks) != volume)
}

// COSMA balanced_divisors: maximize utilization, then minimize distance
// from a cubic local problem, retaining the first candidate on ties.
fn balanced([m, n, k]: Shape, ranks: u32) -> Shape {
    let caps = [
        (m / MIN_LOCAL).min(n),
        (n / MIN_LOCAL).min(k),
        (k / MIN_LOCAL).min(n),
    ]
    .map(|x| x.max(1));
    let p = ranks.min(caps.into_iter().fold(1, u32::saturating_mul));
    let target = target_sixths([m, n, k], p);
    let mut best = [1; 3];
    let mut score = (u32::MAX, u64::MAX);
    for a in divisors(p) {
        if a > caps[M] {
            break;
        }
        for b in divisors(p / a) {
            if b > caps[N] {
                break;
            }
            let c = (p / a / b).min(caps[K]);
            let error = [m / a, n / b, k / c]
                .map(|d| (6 * u64::from(d)).abs_diff(target))
                .iter()
                .sum::<u64>()
                / 6;
            let candidate = (p - a * b * c, error);
            if candidate < score {
                score = candidate;
                best = [a, b, c];
            }
        }
    }
    best
}

fn parallel_steps(mut local: Shape, mut remaining: Shape, steps: &mut Vec<Split>) {
    while remaining != [1; 3] {
        let axis = longest(std::array::from_fn(|i| {
            if remaining[i] > 1 { local[i] } else { 0 }
        }));
        // Strategy::divide keeps the current axis on ties, even when
        // another axis would win the initial m, n, k tie break.
        let mut factor = 1;
        loop {
            let p = remaining[axis];
            let prime = (2..=p.isqrt()).find(|&i| p.is_multiple_of(i)).unwrap_or(p);
            remaining[axis] /= prime;
            local[axis] /= prime;
            factor *= prime;
            if remaining[axis] == 1 || local[axis] < local[longest(local)] {
                break;
            }
        }
        match steps.last_mut() {
            Some(Split::Parallel(d, parts)) if *d == axis => *parts *= factor,
            _ => steps.push(Split::Parallel(axis, factor)),
        }
    }
}

// Areas indexed by the missing dimension: B, A, C.
fn areas(shape: Shape) -> [u128; 3] {
    let [m, n, k] = shape.map(u128::from);
    [n * k, m * k, m * n]
}

fn estimate(mut shape: Shape, mut ranks: u32, steps: &[Split]) -> (u128, u128) {
    let full = areas(shape);
    let resident = full.map(|x| x.div_ceil(ranks.into()));
    let staging = resident;
    let mut expansions = [[0u128; 2]; 3];
    let mut traffic = 0;
    let mut copies = [1u128; 3];
    for &step in steps {
        let (axis, parts) = match step {
            Split::Sequential(d, p) => (d, p),
            Split::Parallel(d, p) => {
                ranks /= p;
                // Each previous split on d repeats the entire opposite matrix.
                // Splits on the other axes partition its area exactly.
                traffic += copies[d] * full[d] * u128::from(p - 1);
                let expanded = areas(shape)[d].div_ceil(ranks.into());
                let [large, small] = &mut expansions[d];
                if expanded > *small {
                    *small = expanded;
                    if *small > *large {
                        std::mem::swap(large, small);
                    }
                }
                (d, p)
            }
        };
        copies[axis] *= u128::from(parts);
        shape[axis] = shape[axis].div_ceil(parts);
    }
    let scratch = areas(shape).into_iter().sum::<u128>();
    let peak = resident.iter().sum::<u128>()
        + staging.iter().sum::<u128>()
        + expansions.iter().flatten().sum::<u128>()
        + scratch;
    (peak, traffic)
}
