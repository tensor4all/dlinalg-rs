//! Distributed back transformation test, launched with 1, 4 or 6 ranks under a
//! timeout. The orthogonal factors are rebuilt from the stored reflectors in
//! `Complex64`, one reflector at a time, and compared with the routines applied
//! to the identity.

use dlinalg::{
    Axis, BandReduction, BulgeBlocks, Distribution, Matrix, TridiagScalar, Tridiagonal,
    band_to_tridiagonal, bt_band_to_tridiagonal, bt_reduction_to_band, mpi::Grid,
    reduction_to_band,
};
use dlinalg_flow::{Options, Stats};
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use std::ops::Range;
use threadteam::{Exec, Pool};

trait Element: TridiagScalar + std::fmt::Debug {
    const EPS: f64;
    /// The imaginary part is dropped by real types.
    fn new(re: f64, im: f64) -> Self;
    fn wide(self) -> Complex64;
    fn wide_real(x: Self::Float) -> f64;
}

macro_rules! element {
    ($t:ty, $r:ty, $new:expr, $wide:expr) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            fn new(re: f64, im: f64) -> Self {
                let new: fn($r, $r) -> $t = $new;
                new(re as $r, im as $r)
            }
            fn wide(self) -> Complex64 {
                let wide: fn($t) -> Complex64 = $wide;
                wide(self)
            }
            fn wide_real(x: $r) -> f64 {
                f64::from(x)
            }
        }
    };
}
element!(f32, f32, |re, _| re, |x| Complex64::new(x.into(), 0.0));
element!(f64, f64, |re, _| re, |x| Complex64::new(x, 0.0));
element!(Complex32, f32, Complex32::new, |x| Complex64::new(
    x.re.into(),
    x.im.into()
));
element!(Complex64, f64, Complex64::new, |x| x);

#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    tile: usize,
    block: usize,
    band: usize,
    /// Column tile of the transformed matrix.
    col_tile: usize,
    /// Whether rank (0, 0) holds the first block; otherwise the last rank does.
    first_source: bool,
}

const fn case(
    (n, tile, block, band): (usize, usize, usize, usize),
    col_tile: usize,
    first_source: bool,
) -> Case {
    Case {
        n,
        tile,
        block,
        band,
        col_tile,
        first_source,
    }
}

/// From a fixed pseudo-random sequence.
fn random<T: Element>(i: usize, j: usize, seed: u64) -> T {
    let value = |salt: u64| {
        let mut x =
            (i as u64 * 1009 + j as u64 + salt + seed * 7919).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (x >> 40) as f64 / (1u64 << 24) as f64 - 0.5
    };
    T::new(value(1), value(77_777))
}

/// Entry of the Hermitian input of the reduction to band form.
fn hermitian<T: Element>(i: usize, j: usize) -> T {
    let x = random::<T>(i.max(j), i.min(j), 0).wide();
    match i.cmp(&j) {
        std::cmp::Ordering::Greater => T::new(x.re, x.im),
        std::cmp::Ordering::Equal => T::new(x.re, 0.0),
        std::cmp::Ordering::Less => T::new(x.re, -x.im),
    }
}

/// An `n` by `cols` matrix with the rows of the case.
fn distribution(grid: &Grid<'_>, case: Case, cols: usize, col: (usize, usize)) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |len: usize, (block, tile): (usize, usize), ranks: i32, rank: i32| {
        let ranks = ranks as usize;
        let source = if case.first_source { 0 } else { ranks - 1 };
        Axis::new(len, block, tile, ranks, rank as usize, source, 0)
    };
    Distribution {
        rows: axis(case.n, (case.block, case.tile), nr, r),
        cols: axis(cols, col, nc, c),
    }
}

fn fill<T: Element>(dist: Distribution, entry: impl Fn(usize, usize) -> T) -> Matrix<T> {
    let mut matrix = Matrix::new(dist, T::ZERO);
    let mut view = matrix.view_mut();
    let mut local = view.local_mut();
    for lj in 0..local.ncols() {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..local.nrows() {
            local[(li, lj)] = entry(dist.rows.global_element(li).unwrap(), j);
        }
    }
    matrix
}

fn sum(world: &SimpleCommunicator, data: &[Complex64]) -> Vec<Complex64> {
    let mut out = vec![Complex64::default(); data.len()];
    world.all_reduce_into(data, &mut out[..], SystemOperation::sum());
    out
}

/// The whole matrix, column-major, on every rank.
fn gather<T: Element>(world: &SimpleCommunicator, matrix: &Matrix<T>) -> Vec<Complex64> {
    let dist = matrix.distribution();
    let n = dist.rows.len();
    let mut out = vec![Complex64::default(); n * dist.cols.len()];
    let local = matrix.local();
    for lj in 0..local.ncols() {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..local.nrows() {
            out[dist.rows.global_element(li).unwrap() + j * n] = local[(li, lj)].wide();
        }
    }
    sum(world, &out)
}

fn norm(a: &[Complex64]) -> f64 {
    a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn distance(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    norm(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>())
}

fn identity(n: usize) -> Vec<Complex64> {
    let mut q = vec![Complex64::default(); n * n];
    for j in 0..n {
        q[j + j * n] = 1.0.into();
    }
    q
}

/// `a b`, or `a b^H`, for `n` by `n` matrices.
fn product(a: &[Complex64], b: &[Complex64], n: usize, adjoint: bool) -> Vec<Complex64> {
    let mut out = vec![Complex64::default(); n * n];
    for j in 0..n {
        for l in 0..n {
            let x = if adjoint {
                b[j + l * n].conj()
            } else {
                b[l + j * n]
            };
            for i in 0..n {
                out[i + j * n] += a[i + l * n] * x;
            }
        }
    }
    out
}

/// `a <- H a` for `H = I - tau v v^H`, `v` starting at `head`.
fn apply(a: &mut [Complex64], n: usize, head: usize, v: &[Complex64], tau: Complex64) {
    for column in a.chunks_exact_mut(n) {
        let column = &mut column[head..head + v.len()];
        let dot: Complex64 = v.iter().zip(column.iter()).map(|(v, a)| v.conj() * a).sum();
        for (a, v) in column.iter_mut().zip(v) {
            *a -= tau * v * dot;
        }
    }
}

/// The orthogonal factor of the reduction to band form.
fn band_factor<T: Element>(
    world: &SimpleCommunicator,
    grid: &Grid<'_>,
    case: Case,
    matrix: &Matrix<T>,
    taus: &[Vec<T>],
) -> Vec<Complex64> {
    let Case { n, band, .. } = case;
    let stored = gather(world, matrix);
    let mut all = vec![Complex64::default(); n];
    if grid.coords().0 == 0 {
        for (panel, taus) in taus.iter().enumerate() {
            for (i, tau) in taus.iter().enumerate() {
                all[panel * band + i] = tau.wide();
            }
        }
    }
    let taus = sum(world, &all);
    let mut q = identity(n);
    for j in (0..n.saturating_sub(band + 1)).rev() {
        let mut v = stored[j + band + j * n..(j + 1) * n].to_vec();
        v[0] = 1.0.into();
        apply(&mut q, n, j + band, &v, taus[j]);
    }
    q
}

/// The orthogonal factor of the band to tridiagonal reduction.
fn tridiagonal_factor<T: Element>(
    world: &SimpleCommunicator,
    case: Case,
    reflectors: &Matrix<T>,
) -> Vec<Complex64> {
    let Case { n, band, .. } = case;
    let stored = gather(world, reflectors);
    let mut q = identity(n);
    for s in (0..n.saturating_sub(if T::COMPLEX { 1 } else { 2 })).rev() {
        let steps = if band == 1 || s + 2 == n {
            1
        } else {
            (n - s - 2).div_ceil(band)
        };
        for k in (0..steps).rev() {
            let head = s + 1 + k * band;
            let len = band.min(n - head);
            let first = (s / band + k) * band + s * n;
            let mut v = stored[first..first + len].to_vec();
            v[0] = 1.0.into();
            apply(&mut q, n, head, &v, stored[first]);
        }
    }
    q
}

fn bits<T: Element>(matrix: &Matrix<T>) -> Vec<(u64, u64)> {
    let local = matrix.local();
    let mut out = Vec::new();
    for j in 0..local.ncols() {
        for i in 0..local.nrows() {
            let x = local[(i, j)].wide();
            out.push((x.re.to_bits(), x.im.to_bits()));
        }
    }
    out
}

struct Reduced<T: TridiagScalar> {
    /// The band matrix and the reflectors which lead to it.
    matrix: Matrix<T>,
    band: BandReduction<T>,
    tridiagonal: Tridiagonal<T>,
}

fn reduce<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, case: Case) -> Reduced<T> {
    // Inline: starting a team costs more than these small problems.
    let options = Options {
        serial: true,
        ..Options::default()
    };
    let dist = distribution(grid, case, case.n, (case.block, case.tile));
    let mut matrix = fill(dist, hermitian::<T>);
    let band = reduction_to_band(exec, options, grid, &mut matrix.view_mut(), case.band);
    let tridiagonal = band_to_tridiagonal(
        exec,
        options,
        grid,
        &matrix.view_mut(),
        case.band,
        BulgeBlocks::default(),
    )
    .unwrap();
    Reduced {
        matrix,
        band,
        tridiagonal,
    }
}

#[derive(Clone, Copy, Debug)]
enum Routine {
    ReductionToBand,
    BandToTridiagonal,
}

/// Transform the columns `cols` of `target`.
fn transform<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    serial: bool,
    (routine, band): (Routine, usize),
    reduced: &mut Reduced<T>,
    target: &mut Matrix<T>,
    cols: Range<usize>,
) -> Stats {
    let options = Options {
        serial,
        ..Options::default()
    };
    let rows = 0..target.distribution().rows.len();
    let mut view = target.view_mut();
    let mut view = view.submatrix_mut(rows, cols);
    match routine {
        Routine::ReductionToBand => bt_reduction_to_band(
            exec,
            options,
            grid,
            band,
            &mut view,
            &reduced.matrix.view_mut(),
            &reduced.band.taus,
        ),
        Routine::BandToTridiagonal => bt_band_to_tridiagonal(
            exec,
            options,
            grid,
            band,
            &mut view,
            &reduced.tridiagonal.reflectors,
        ),
    }
}

/// Largest error in units of the bound, by check.
#[derive(Default)]
struct Worst([(f64, &'static str); 4]);

impl Worst {
    fn check(&mut self, index: usize, name: &'static str, error: f64, bound: f64, context: &str) {
        assert!(error <= bound, "{name} {error} > {bound}: {context}");
        if bound > 0.0 {
            self.0[index] = (self.0[index].0.max(error / bound), name);
        }
    }
}

/// `thorough` adds a large block, workers for the full transformations, and the
/// comparison between worker counts.
fn check<T: Element>(world: &SimpleCommunicator, grid: &Grid<'_>, pool: &Pool, thorough: bool) {
    let mut cases = vec![
        // Band width equal to the tile size, and a multiple of it.
        case((16, 4, 4, 4), 4, true),
        case((19, 4, 4, 4), 4, false),
        // Band width smaller than the tile size; other column tiles.
        case((17, 4, 4, 2), 3, false),
        case((23, 6, 6, 2), 5, true),
        // Blocks of several tiles.
        case((22, 4, 8, 2), 4, false),
        // Band width one.
        case((9, 4, 4, 1), 4, false),
        case((8, 2, 2, 1), 3, true),
        // One tile, so most ranks hold nothing.
        case((5, 8, 8, 2), 2, false),
        case((7, 8, 8, 4), 8, false),
        // Smaller than the grid, and few or no reflectors.
        case((0, 4, 4, 2), 4, true),
        case((1, 4, 4, 2), 4, false),
        case((2, 4, 4, 2), 1, false),
        case((3, 2, 2, 1), 2, false),
        case((3, 4, 4, 4), 4, false),
        case((4, 2, 2, 2), 1, true),
    ];
    if thorough {
        // More reflectors in a block than are applied together.
        cases.push(case((68, 66, 66, 66), 20, false));
    }
    let mut exec = Exec::new(pool, 3).unwrap();
    let mut worst = Worst::default();
    for (number, case) in cases.into_iter().enumerate() {
        let n = case.n;
        let context = format!(
            "{case:?} {} grid {:?}",
            std::any::type_name::<T>(),
            grid.shape()
        );
        let bound = 100.0 * n as f64 * T::EPS;
        let mut reduced = reduce::<T>(grid, &mut exec, case);
        let expected = [
            (
                Routine::ReductionToBand,
                band_factor(world, grid, case, &reduced.matrix, &reduced.band.taus),
            ),
            (
                Routine::BandToTridiagonal,
                tridiagonal_factor(world, case, &reduced.tridiagonal.reflectors),
            ),
        ];

        // The identity, followed by some other columns.
        let cols = n + 3;
        let dist = distribution(grid, case, cols, (case.col_tile, case.col_tile));
        let entry = |i: usize, j: usize| match (j < n, i == j) {
            (true, true) => T::ONE,
            (true, false) => T::ZERO,
            (false, _) => random::<T>(i, j, 1),
        };
        let input = gather(world, &fill(dist, entry));
        // One range per case besides the first: across tiles, at the end, a
        // single column, and none.
        let ranges = [cols / 2..cols, cols - 1..cols, 2..3, 1..1];
        let ranges = [1..cols - 1, ranges[number % ranges.len()].clone()];

        let mut factors = Vec::new();
        for (routine, expected) in &expected {
            let context = format!("{routine:?} {context}");
            let what = (*routine, case.band);
            let mut full = fill(dist, entry);
            transform(
                grid,
                &mut exec,
                !thorough,
                what,
                &mut reduced,
                &mut full,
                0..cols,
            );
            let full = gather(world, &full);

            // The identity gives the orthogonal factor.
            let q = full[..n * n].to_vec();
            worst.check(0, "factor", distance(&q, expected), bound, &context);
            let loss = distance(&product(&q, &q, n, true), &identity(n));
            worst.check(1, "orthogonality", loss, bound, &context);
            factors.push(q);

            // A range of columns gives those columns of the full result, and
            // leaves the others alone.
            for range in &ranges {
                let mut part = fill(dist, entry);
                let columns = range.clone();
                transform(
                    grid,
                    &mut exec,
                    true,
                    what,
                    &mut reduced,
                    &mut part,
                    columns,
                );
                let part = gather(world, &part);
                let inside = range.start * n..range.end * n;
                let error = distance(&part[inside.clone()], &full[inside.clone()]);
                let scale = norm(&input[inside.clone()]);
                let context = format!("columns {range:?} {context}");
                worst.check(2, "range", error, bound * scale, &context);
                assert_eq!(part[..inside.start], input[..inside.start], "{context}");
                assert_eq!(part[inside.end..], input[inside.end..], "{context}");
            }
        }

        // Both together lead from the tridiagonal matrix to the input.
        let q = product(&factors[0], &factors[1], n, false);
        let mut t = vec![Complex64::default(); n * n];
        for j in 0..n {
            t[j + j * n] = T::wide_real(reduced.tridiagonal.diagonal[j]).into();
            if j + 1 < n {
                let x = T::wide_real(reduced.tridiagonal.off_diagonal[j]).into();
                t[j + 1 + j * n] = x;
                t[j + (j + 1) * n] = x;
            }
        }
        let a: Vec<Complex64> = (0..n * n)
            .map(|at| hermitian::<T>(at % n, at / n).wide())
            .collect();
        let rebuilt = product(&product(&q, &t, n, false), &q, n, true);
        let residual = distance(&rebuilt, &a);
        worst.check(3, "residual", residual, bound * norm(&a), &context);
    }
    if world.rank() == 0 {
        println!(
            "{} largest errors relative to the bound: {:.4?}",
            std::any::type_name::<T>(),
            worst.0
        );
    }

    if !thorough {
        return;
    }

    // Bitwise equality: inline, and 1 and 3 workers.
    for case in [case((21, 4, 4, 2), 4, false), case((22, 4, 4, 4), 3, false)] {
        let mut reduced = reduce::<T>(grid, &mut exec, case);
        let cols = case.n;
        let dist = distribution(grid, case, cols, (case.col_tile, case.col_tile));
        for routine in [Routine::ReductionToBand, Routine::BandToTridiagonal] {
            let what = (routine, case.band);
            let mut reference = fill(dist, |i, j| random::<T>(i, j, 1));
            let stats = transform(
                grid,
                &mut exec,
                true,
                what,
                &mut reduced,
                &mut reference,
                0..cols,
            );
            assert_eq!(stats.participants, 1, "{routine:?} {case:?} inline");
            for budget in [2, 4] {
                let mut exec = Exec::new(pool, budget).unwrap();
                // Repeated, for different schedules.
                for _ in 0..2 {
                    let mut out = fill(dist, |i, j| random::<T>(i, j, 1));
                    let stats = transform(
                        grid,
                        &mut exec,
                        false,
                        what,
                        &mut reduced,
                        &mut out,
                        0..cols,
                    );
                    // A refused team falls back to serial, which would compare
                    // inline against inline.
                    assert_eq!(stats.participants, budget, "{routine:?} {case:?}");
                    assert_eq!(
                        bits(&out),
                        bits(&reference),
                        "{routine:?} {case:?} budget {budget}"
                    );
                }
            }
        }
    }
}

fn main() {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let world = universe.world();
    let (r, c) = match world.size() {
        1 => (1, 1),
        4 => (2, 2),
        6 => (2, 3),
        n => panic!("unsupported MPI size {n}"),
    };
    let grid = Grid::new(&universe, r, c).unwrap();
    let pool = Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    check::<f32>(&world, &grid, &pool, false);
    check::<f64>(&world, &grid, &pool, true);
    check::<Complex32>(&world, &grid, &pool, false);
    check::<Complex64>(&world, &grid, &pool, true);
}
