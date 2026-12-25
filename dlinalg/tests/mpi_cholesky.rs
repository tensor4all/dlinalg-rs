//! Distributed Cholesky test, launched with 1, 4 or 6 ranks under a timeout.

use dlinalg::{Axis, CholeskyReport, CholeskyScalar, Distribution, MatrixMut, cholesky, mpi::Grid};
use dlinalg_flow::Options;
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: CholeskyScalar + Default + std::fmt::Debug {
    const EPS: f64;
    type Bits: Eq + std::fmt::Debug;
    /// The imaginary part is dropped by real types.
    fn new(re: f64, im: f64) -> Self;
    fn parts(self) -> (f64, f64);
    fn to_bits(self) -> Self::Bits;
}

macro_rules! real {
    ($t:ty, $bits:ty) => {
        impl Element for $t {
            const EPS: f64 = <$t>::EPSILON as f64;
            type Bits = $bits;
            fn new(re: f64, _: f64) -> Self {
                re as $t
            }
            fn parts(self) -> (f64, f64) {
                (self as f64, 0.0)
            }
            fn to_bits(self) -> Self::Bits {
                self.to_bits()
            }
        }
    };
}
macro_rules! complex {
    ($t:ty, $r:ty, $bits:ty) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            type Bits = ($bits, $bits);
            fn new(re: f64, im: f64) -> Self {
                <$t>::new(re as $r, im as $r)
            }
            fn parts(self) -> (f64, f64) {
                (self.re as f64, self.im as f64)
            }
            fn to_bits(self) -> Self::Bits {
                (self.re.to_bits(), self.im.to_bits())
            }
        }
    };
}
real!(f32, u32);
real!(f64, u64);
complex!(Complex32, f32, u32);
complex!(Complex64, f64, u64);

#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    tile: usize,
    block: usize,
    offset: usize,
    source: (usize, usize),
}

/// A seeded value in `[-0.5, 0.5)`.
fn random(i: usize, j: usize, salt: u64) -> f64 {
    let mut x = (i as u64) << 32 ^ j as u64 ^ salt ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

/// The lower triangle of a Hermitian, strictly diagonally dominant matrix.
fn lower(n: usize, i: usize, j: usize) -> (f64, f64) {
    if i == j {
        (n as f64 + 1.0 + random(i, j, 1), 0.0)
    } else {
        (random(i, j, 1), random(i, j, 2))
    }
}

fn distribution(grid: &Grid<'_>, case: Case) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |ranks: i32, rank: i32, source| {
        Axis::new(
            case.n,
            case.block,
            case.tile,
            ranks as usize,
            rank as usize,
            source,
            case.offset,
        )
    };
    Distribution {
        rows: axis(nr, r, case.source.0),
        cols: axis(nc, c, case.source.1),
    }
}

/// Local storage with NaN in the strict upper triangle, so that reading it
/// would spoil the factor.
fn local<T: Element>(dist: Distribution, entry: impl Fn(usize, usize) -> (f64, f64)) -> Vec<T> {
    let (rows, cols) = dist.local_shape();
    let mut data = vec![T::default(); rows * cols];
    for j in 0..cols {
        for i in 0..rows {
            let (gi, gj) = (
                dist.rows.global_element(i).unwrap(),
                dist.cols.global_element(j).unwrap(),
            );
            let (re, im) = if gi < gj {
                (f64::NAN, f64::NAN)
            } else {
                entry(gi, gj)
            };
            data[i + j * rows] = T::new(re, im);
        }
    }
    data
}

fn bits<T: Element>(data: &[T]) -> Vec<T::Bits> {
    data.iter().map(|x| x.to_bits()).collect()
}

fn factor<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    options: Options,
    dist: Distribution,
    data: &mut [T],
) -> CholeskyReport {
    let ld = dist.local_shape().0.max(1);
    let mut matrix = MatrixMut::from_scalapack(dist, data, ld);
    cholesky(exec, options, grid, &mut matrix)
}

fn residual<T: Element>(world: &SimpleCommunicator, dist: Distribution, data: &[T]) {
    let n = dist.rows.len();
    let (rows, cols) = dist.local_shape();
    let mut send = vec![T::default(); n * n];
    for j in 0..cols {
        for i in 0..rows {
            let (gi, gj) = (
                dist.rows.global_element(i).unwrap(),
                dist.cols.global_element(j).unwrap(),
            );
            if gi >= gj {
                send[gi + gj * n] = data[i + j * rows];
            }
        }
    }
    let mut l = vec![T::default(); n * n];
    world.all_reduce_into(&send[..], &mut l[..], SystemOperation::sum());
    let (mut error, mut norm) = (0.0, 0.0);
    for j in 0..n {
        for i in j..n {
            let (mut re, mut im) = (0.0, 0.0);
            for k in 0..=j {
                let (a, b) = l[i + k * n].parts();
                let (c, d) = l[j + k * n].parts();
                re += a * c + b * d;
                im += b * c - a * d;
            }
            let (are, aim) = T::new(lower(n, i, j).0, lower(n, i, j).1).parts();
            let weight = if i == j { 1.0 } else { 2.0 };
            error += weight * ((re - are).powi(2) + (im - aim).powi(2));
            norm += weight * (are * are + aim * aim);
        }
    }
    let bound = 100.0 * n as f64 * T::EPS;
    assert!(
        error.sqrt() <= bound * norm.sqrt(),
        "residual {} above {bound}",
        (error / norm).sqrt()
    );
}

/// Serial, parallel, mixed, repeated and throttled runs give the same bits.
fn positive_definite<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, case: Case) {
    let world = SimpleCommunicator::world();
    let dist = distribution(grid, case);
    let input: Vec<T> = local(dist, |i, j| lower(case.n, i, j));
    let serial = Options {
        serial: true,
        ..Options::default()
    };
    let parallel = Options::default();
    let mixed = Options {
        serial: world.rank() % 2 == 0,
        ..Options::default()
    };
    let throttled = Options {
        live_limit: std::num::NonZeroUsize::new(3),
        ..Options::default()
    };
    let mut first = None;
    for options in [serial, parallel, mixed, parallel, throttled] {
        let mut data = input.clone();
        let report = factor(grid, exec, options, dist, &mut data);
        assert_eq!(report.info, 0, "{case:?}");
        assert!(report.concurrent_steps <= report.overlapped_steps);
        if options.serial {
            assert_eq!(report.overlapped_steps, 0);
            assert_eq!(report.concurrent_steps, 0);
        } else if grid.shape() != (1, 1) && report.stats.participants <= 2 {
            // In multi-rank mode the coordinator does not run compute kernels,
            // so a 2-participant team has only one compute worker.
            assert_eq!(report.concurrent_steps, 0);
        }
        let (rows, cols) = dist.local_shape();
        for j in 0..cols {
            for i in 0..rows {
                if dist.rows.global_element(i) < dist.cols.global_element(j) {
                    let at = i + j * rows;
                    assert_eq!(bits(&[data[at]]), bits(&[input[at]]), "upper triangle");
                }
            }
        }
        match &first {
            None => {
                residual(&world, dist, &data);
                first = Some(bits(&data));
            }
            Some(first) => assert_eq!(first, &bits(&data), "{case:?} {options:?}"),
        }
    }
}

/// Consecutive steps overlap on at least one rank. Kernels running at the same
/// moment are only reported: that depends on the CPUs the launcher grants.
fn lookahead<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, case: Case) {
    let world = SimpleCommunicator::world();
    let dist = distribution(grid, case);
    let mut data: Vec<T> = local(dist, |i, j| lower(case.n, i, j));
    let report = factor(grid, exec, Options::default(), dist, &mut data);
    assert_eq!(report.info, 0, "{case:?}");
    assert_eq!(report.stats.participants, 3);
    assert!(report.concurrent_steps <= report.overlapped_steps);
    let counts = [
        report.overlapped_steps as u64,
        report.concurrent_steps as u64,
    ];
    let mut totals = [0_u64; 2];
    world.all_reduce_into(&counts[..], &mut totals[..], SystemOperation::sum());
    let [overlapped, concurrent] = totals;
    if world.rank() == 0 {
        println!(
            "lookahead: {overlapped} overlapped, {concurrent} concurrent steps over all ranks, {} steps, {} ranks",
            dist.rows.tiles(),
            world.size()
        );
    }
    assert!(overlapped > 0, "no lookahead overlap of consecutive steps");
}

/// Every rank reports the first failing minor, and nothing hangs.
fn indefinite<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, case: Case) {
    let n = case.n;
    let dist = distribution(grid, case);
    // Failing pivots (several in the last case), and the value put there.
    let failures: [(&[usize], f64); 5] = [
        (&[0], -1.0),
        (&[n / 2], -1.0),
        (&[n - 1], -1.0),
        (&[n / 2], f64::NAN),
        (&[n / 3, n - 2], -1.0),
    ];
    for (pivots, value) in failures {
        for serial in [true, false] {
            let mut data: Vec<T> = local(dist, |i, j| {
                if i == j && pivots.contains(&i) {
                    (value, 0.0)
                } else {
                    lower(n, i, j)
                }
            });
            let options = Options {
                serial,
                ..Options::default()
            };
            let report = factor(grid, exec, options, dist, &mut data);
            assert_eq!(report.info, pivots[0] + 1, "{case:?} {pivots:?} {value}");
        }
    }
}

fn scalar<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, concurrent: &mut Exec<'_>) {
    let (nr, nc) = grid.shape();
    let last = (nr as usize - 1, nc as usize - 1);
    let case = |n, tile, block, offset, source| Case {
        n,
        tile,
        block,
        offset,
        source,
    };
    for case in [
        case(0, 2, 2, 0, last),
        // Smaller than the 2x2 and 2x3 grids.
        case(1, 2, 2, 0, last),
        case(3, 4, 4, 0, last),
        // Not a multiple of the tile size.
        case(13, 3, 3, 0, last),
        case(13, 3, 3, 0, (0, 0)),
        // Several tiles per block, and a partial first tile.
        case(13, 2, 4, 0, last),
        case(11, 3, 3, 2, last),
        // Diagonal tile above 64, the largest unblocked order in colmat.
        case(100, 70, 70, 0, last),
    ] {
        positive_definite::<T>(grid, exec, case);
    }
    let large = case(48, 4, 4, 0, last);
    positive_definite::<T>(grid, exec, large);
    // Kernels must outlast the submission of a step. With smaller tiles, idle
    // workers can finish all updates of a step before the next panel exists.
    lookahead::<T>(grid, concurrent, case(480, 40, 40, 0, last));
    indefinite::<T>(grid, exec, case(13, 3, 3, 0, last));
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
    // Three participants give the coordinator two compute workers in multi-rank
    // mode, so panel and trailing-update kernels of consecutive steps can run
    // concurrently on the same rank during `lookahead`, given enough CPUs.
    let pool = Pool::builder()
        .threads(3)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let mut exec = Exec::new(&pool, 2).unwrap();
    let mut concurrent = Exec::new(&pool, 3).unwrap();
    scalar::<f32>(&grid, &mut exec, &mut concurrent);
    scalar::<f64>(&grid, &mut exec, &mut concurrent);
    scalar::<Complex32>(&grid, &mut exec, &mut concurrent);
    scalar::<Complex64>(&grid, &mut exec, &mut concurrent);
}
