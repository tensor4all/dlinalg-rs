//! Tridiagonal divide and conquer, launched with 1, 4 or 6 ranks under a
//! timeout.

use dlinalg::{Axis, Distribution, EigenvectorScalar, MatrixMut, mpi::Grid, tridiagonal_eigen};
use dlinalg_flow::Options;
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: EigenvectorScalar {
    const EPS: f64;
    /// The largest power of ten used to scale the test matrices.
    const RANGE: i32;
    fn wide(self) -> Complex64;
    fn float(value: f64) -> Self::Float;
    fn wide_float(value: Self::Float) -> f64;
}

macro_rules! element {
    ($t:ty, $r:ty, $range:literal, $wide:expr) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            const RANGE: i32 = $range;
            fn wide(self) -> Complex64 {
                $wide(self)
            }
            fn float(value: f64) -> $r {
                value as $r
            }
            fn wide_float(value: $r) -> f64 {
                value as f64
            }
        }
    };
}
element!(f32, f32, 30, |x| Complex64::new(x as f64, 0.0));
element!(f64, f64, 290, |x| Complex64::new(x, 0.0));
element!(Complex32, f32, 30, |x: Complex32| Complex64::new(
    x.re as f64,
    x.im as f64
));
element!(Complex64, f64, 290, |x| x);

/// A seeded value in `[-0.5, 0.5)`.
fn random(i: usize, salt: u64) -> f64 {
    let mut x = i as u64 ^ salt << 48 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

#[derive(Clone, Copy, Debug)]
enum Problem {
    Random,
    /// Random entries scaled close to the smallest or largest numbers.
    Tiny,
    Huge,
    /// Pairs of close eigenvalues, the closest agreeing to rounding.
    Wilkinson,
    /// Everything is deflated.
    Uncoupled,
    /// Couplings of exactly zero, some of them at the cuts.
    Split,
    /// Known eigenvalues.
    Laplacian,
}

impl Problem {
    const ALL: [Self; 7] = [
        Self::Random,
        Self::Tiny,
        Self::Huge,
        Self::Wilkinson,
        Self::Uncoupled,
        Self::Split,
        Self::Laplacian,
    ];

    /// Diagonal and off-diagonal entries.
    fn matrix(self, n: usize, eps: f64, range: i32) -> (Vec<f64>, Vec<f64>) {
        let scale = match self {
            Self::Tiny => 10_f64.powi(-range),
            Self::Huge => 10_f64.powi(range),
            _ => 1.0,
        };
        let d = |i: usize| match self {
            Self::Random | Self::Tiny | Self::Huge | Self::Split => scale * random(i, 1),
            Self::Wilkinson => (i as f64 - (n as f64 - 1.0) / 2.0).abs(),
            Self::Uncoupled => 1.0,
            Self::Laplacian => 2.0,
        };
        let e = |i: usize| match self {
            Self::Random | Self::Tiny | Self::Huge => scale * random(i, 2),
            Self::Wilkinson => 1.0,
            Self::Uncoupled => 0.01 * eps,
            Self::Split if i % 3 == 2 => 0.0,
            Self::Split => random(i, 2),
            Self::Laplacian => -1.0,
        };
        ((0..n).map(d).collect(), (1..n).map(|i| e(i - 1)).collect())
    }
}

/// The distribution of a matrix on this rank.
#[derive(Clone, Copy, Debug)]
struct Layout {
    tile: usize,
    block: usize,
    offset: usize,
    source: (usize, usize),
}

fn distribution(grid: &Grid<'_>, n: usize, layout: Layout) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |ranks: i32, rank: i32, source| {
        Axis::new(
            n,
            layout.block,
            layout.tile,
            ranks as usize,
            rank as usize,
            source,
            layout.offset,
        )
    };
    Distribution {
        rows: axis(nr, r, layout.source.0),
        cols: axis(nc, c, layout.source.1),
    }
}

/// The global matrix in column-major order, on every rank.
fn gather<T: Element>(dist: Distribution, data: &[T]) -> Vec<f64> {
    let n = dist.rows.len();
    let (rows, cols) = dist.local_shape();
    let mut send = vec![0.0; n * n];
    for j in 0..cols {
        for i in 0..rows {
            let x = data[i + j * rows].wide();
            assert_eq!(x.im, 0.0);
            let row = dist.rows.global_element(i).unwrap();
            send[row + dist.cols.global_element(j).unwrap() * n] = x.re;
        }
    }
    let mut all = vec![0.0; n * n];
    SimpleCommunicator::world().all_reduce_into(&send[..], &mut all[..], SystemOperation::sum());
    all
}

fn norm(x: impl Iterator<Item = f64>) -> f64 {
    x.map(|x| x * x).sum::<f64>().sqrt()
}

/// Residual, orthogonality, order, and exact eigenvalues where known.
fn check(problem: Problem, d: &[f64], e: &[f64], values: &[f64], q: &[f64], eps: f64, what: &str) {
    let n = d.len();
    let bound = 100.0 * n as f64 * eps;
    assert_eq!(values.len(), n);
    assert!(values.windows(2).all(|x| x[0] <= x[1]), "{what}: unsorted");
    // Divide by the largest entry first, so that squares stay in range.
    let scale = d.iter().chain(e).fold(0.0_f64, |m, x| m.max(x.abs()));
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let (d, e): (Vec<_>, Vec<_>) = (
        d.iter().map(|x| x / scale).collect(),
        e.iter().map(|x| x / scale).collect(),
    );
    let matrix_norm = norm(d.iter().chain(&e).chain(&e).copied());
    let at = |i: usize, j: usize| q[i + j * n];
    let residual = norm((0..n * n).map(|k| {
        let (i, j) = (k % n, k / n);
        let mut sum = (d[i] - values[j] / scale) * at(i, j);
        if i > 0 {
            sum += e[i - 1] * at(i - 1, j);
        }
        if i + 1 < n {
            sum += e[i] * at(i + 1, j);
        }
        sum
    }));
    // Not `>`, which would accept NaN.
    assert!(
        residual <= bound * matrix_norm,
        "{what}: residual {:e} above {bound:e}",
        residual / matrix_norm
    );
    let loss = norm((0..n * n).map(|k| {
        let (i, j) = (k % n, k / n);
        let dot: f64 = (0..n).map(|l| at(l, i) * at(l, j)).sum();
        dot - f64::from(u8::from(i == j))
    }));
    assert!(
        loss <= bound,
        "{what}: orthogonality {loss:e} above {bound:e}"
    );
    for (j, value) in values.iter().enumerate() {
        let exact = match problem {
            Problem::Laplacian => {
                let angle = (j + 1) as f64 * std::f64::consts::PI / (n + 1) as f64;
                2.0 - 2.0 * angle.cos()
            }
            Problem::Uncoupled => 1.0,
            _ => continue,
        };
        assert!((value - exact).abs() <= bound * matrix_norm, "{what}: {j}");
    }
}

/// Whether all ranks have the same values, bit for bit.
fn assert_same_on_all_ranks(values: &[f64], what: &str) {
    let bits: Vec<u64> = values
        .iter()
        .flat_map(|x| [x.to_bits(), !x.to_bits()])
        .collect();
    let mut largest = vec![0; bits.len()];
    SimpleCommunicator::world().all_reduce_into(
        &bits[..],
        &mut largest[..],
        SystemOperation::max(),
    );
    assert_eq!(bits, largest, "{what}: ranks disagree");
}

/// Execution modes and team sizes, one of the team being the coordinator.
fn modes() -> [(Options, usize); 6] {
    let serial = |serial| Options {
        serial,
        ..Options::default()
    };
    let throttled = Options {
        live_limit: std::num::NonZeroUsize::new(3),
        ..Options::default()
    };
    [
        (serial(true), 1),
        (serial(false), 2),
        (serial(false), 3),
        (serial(false), 4),
        (serial(SimpleCommunicator::world().rank() % 2 == 0), 3),
        (throttled, 3),
    ]
}

fn solve<T: Element>(grid: &Grid<'_>, pool: &Pool, problem: Problem, n: usize, layout: Layout) {
    let what = format!("{problem:?} {n} {layout:?} {}", std::any::type_name::<T>());
    let (d, e) = problem.matrix(n, T::EPS, T::RANGE);
    let [d, e] = [d, e].map(|x| x.into_iter().map(T::float).collect::<Vec<_>>());
    let dist = distribution(grid, n, layout);
    let (rows, cols) = dist.local_shape();
    // Rows of padding, which must not change.
    let ld = rows + 2;
    let mut first = None;
    for (options, threads) in modes() {
        let mut exec = Exec::new(pool, threads).unwrap();
        // The previous content must not matter.
        let mut buffer = vec![T::from_float(T::float(f64::NAN)); ld * cols];
        let mut q = MatrixMut::from_scalapack(dist, &mut buffer, ld);
        let result = tridiagonal_eigen(&mut exec, options, grid, &d, &e, &mut q);
        assert!(!result.stats.team_refused, "{what}: no team");
        let values: Vec<_> = result
            .eigenvalues
            .iter()
            .map(|&x| T::wide_float(x))
            .collect();
        assert_same_on_all_ranks(&values, &what);
        let mut local = Vec::with_capacity(rows * cols);
        for column in buffer.chunks_exact(ld) {
            local.extend_from_slice(&column[..rows]);
            assert!(
                column[rows..].iter().all(|x| x.wide().re.is_nan()),
                "padding"
            );
        }
        let bits = |x: &f64| x.to_bits();
        let all_bits: Vec<_> = values
            .iter()
            .map(bits)
            .chain(local.iter().map(|x| x.wide().re.to_bits()))
            .collect();
        // The first run is checked against the matrix, the others against it.
        // The condition must not differ between ranks: checking is collective.
        if let Some(first) = &first {
            assert!(*first == all_bits, "{what}: {options:?} {threads} threads");
            continue;
        }
        first = Some(all_bits);
        let q = gather(dist, &local);
        if n > 0 {
            let wide = |x: &[T::Float]| x.iter().map(|&x| T::wide_float(x)).collect::<Vec<_>>();
            check(problem, &wide(&d), &wide(&e), &values, &q, T::EPS, &what);
        }
    }
}

fn scalar<T: Element>(grid: &Grid<'_>, pool: &Pool, all: bool) {
    let (nr, nc) = grid.shape();
    let last = (nr as usize - 1, nc as usize - 1);
    let layout = |tile, block, offset, source| Layout {
        tile,
        block,
        offset,
        source,
    };
    let cases = [
        // Not a multiple of the tile size.
        (13, layout(3, 3, 0, last)),
        // Smaller than the 2x2 and 2x3 grids.
        (1, layout(2, 2, 0, last)),
        (3, layout(4, 4, 0, last)),
        (0, layout(3, 3, 0, last)),
        (2, layout(1, 1, 0, (0, 0))),
        // Tiles of one element.
        (7, layout(1, 1, 0, last)),
        // Several tiles per block, and a partial first tile.
        (13, layout(2, 4, 0, (0, 0))),
        (11, layout(3, 3, 2, last)),
        (41, layout(5, 5, 0, last)),
    ];
    for (n, layout) in cases {
        for problem in Problem::ALL {
            if all || (n == 13 && matches!(problem, Problem::Random | Problem::Wilkinson)) {
                solve::<T>(grid, pool, problem, n, layout);
            }
        }
    }
}

fn main() {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let (r, c) = match universe.world().size() {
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
    scalar::<f64>(&grid, &pool, true);
    scalar::<f32>(&grid, &pool, true);
    scalar::<Complex32>(&grid, &pool, false);
    scalar::<Complex64>(&grid, &pool, false);
}
