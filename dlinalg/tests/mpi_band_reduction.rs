//! Distributed reduction to band test, launched with 1, 4 or 6 ranks under a
//! timeout. `Q` is rebuilt from the stored reflectors and their scalar factors
//! only, in `Complex64`, independently of the factorization's `T` factor.

use dlinalg::{Axis, BandScalar, Distribution, MatrixMut, mpi::Grid, reduction_to_band};
use dlinalg_flow::{Options, Stats};
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: BandScalar + std::fmt::Debug {
    const EPS: f64;
    const MAX: f64;
    /// The imaginary part is dropped by real types.
    fn new(re: f64, im: f64) -> Self;
    fn wide(self) -> Complex64;
}

macro_rules! real {
    ($t:ty) => {
        impl Element for $t {
            const EPS: f64 = <$t>::EPSILON as f64;
            const MAX: f64 = <$t>::MAX as f64;
            fn new(re: f64, _: f64) -> Self {
                re as $t
            }
            fn wide(self) -> Complex64 {
                Complex64::new(self as f64, 0.0)
            }
        }
    };
}
macro_rules! complex {
    ($t:ty, $r:ty) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            const MAX: f64 = <$r>::MAX as f64;
            fn new(re: f64, im: f64) -> Self {
                <$t>::new(re as $r, im as $r)
            }
            fn wide(self) -> Complex64 {
                Complex64::new(self.re as f64, self.im as f64)
            }
        }
    };
}
real!(f32);
real!(f64);
complex!(Complex32, f32);
complex!(Complex64, f64);

#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    tile: usize,
    block: usize,
    band: usize,
    /// Whether rank (0, 0) holds the first block; otherwise the last rank does.
    first_source: bool,
}

const fn case(n: usize, tile: usize, block: usize, band: usize, first_source: bool) -> Case {
    Case {
        n,
        tile,
        block,
        band,
        first_source,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Random,
    /// Some rows and columns are zero.
    ZeroColumns,
    /// Already of the requested band width.
    Banded,
    /// Nothing to annihilate at all.
    Diagonal,
    /// A first column of large entries whose squared norm is still finite in
    /// single precision; zero elsewhere.
    Large,
    /// Nonzero entries whose squares underflow in single precision.
    Small,
    /// Nonzero entries near the type's maximum whose `|re| + |im|` overflows
    /// for complex types while the column norm stays finite.
    NearMax,
}

/// Entry of the Hermitian input, from a fixed pseudo-random sequence.
fn entry<T: Element>(input: Input, case: Case, i: usize, j: usize) -> T {
    let (row, col) = (i.max(j), i.min(j));
    let zero = match input {
        Input::Random => false,
        Input::ZeroColumns => [0, 3, 4].contains(&row) || [0, 3, 4].contains(&col),
        Input::Banded => row - col > case.band,
        Input::Diagonal => row != col,
        Input::Large | Input::Small | Input::NearMax => col != 0 || row == 0,
    };
    if zero {
        return T::ZERO;
    }
    if input == Input::Large {
        return T::new(8e18, 0.0);
    }
    if input == Input::Small {
        return T::new(1e-30, 0.0);
    }
    if input == Input::NearMax {
        let (re, im) = if row == 1 {
            (0.1 * T::MAX, -0.1 * T::MAX)
        } else {
            (0.55 * T::MAX, 0.6 * T::MAX)
        };
        return if i >= j {
            T::new(re, im)
        } else {
            T::new(re, -im)
        };
    }
    let value = |salt: u64| {
        let mut x = (row as u64 * 1009 + col as u64 + salt).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (x >> 40) as f64 / (1u64 << 24) as f64 - 0.5
    };
    let re = value(1);
    let im = if row == col { 0.0 } else { value(77_777) };
    if i >= j {
        T::new(re, im)
    } else {
        T::new(re, -im)
    }
}

/// Never read nor written by the reduction.
fn sentinel<T: Element>() -> T {
    T::new(12345.0, 0.0)
}

struct Output<T> {
    local: Vec<T>,
    taus: Vec<Vec<T>>,
    stats: Stats,
}

fn distribution(grid: &Grid<'_>, case: Case) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |ranks: i32, rank: i32| {
        let ranks = ranks as usize;
        let source = if case.first_source { 0 } else { ranks - 1 };
        Axis::new(
            case.n,
            case.block,
            case.tile,
            ranks,
            rank as usize,
            source,
            0,
        )
    };
    Distribution {
        rows: axis(nr, r),
        cols: axis(nc, c),
    }
}

fn reduce<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    serial: bool,
    case: Case,
    input: Input,
) -> Output<T> {
    let dist = distribution(grid, case);
    let (rows, cols) = dist.local_shape();
    let ld = rows.max(1);
    let mut local = vec![sentinel::<T>(); ld * cols];
    for lj in 0..cols {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..rows {
            let i = dist.rows.global_element(li).unwrap();
            if i >= j {
                local[li + lj * ld] = entry(input, case, i, j);
            }
        }
    }
    let options = Options {
        serial,
        ..Options::default()
    };
    let mut matrix = MatrixMut::from_scalapack(dist, &mut local, ld);
    let result = reduction_to_band(exec, options, grid, &mut matrix, case.band);
    Output {
        local,
        taus: result.taus,
        stats: result.stats,
    }
}

fn sum(world: &SimpleCommunicator, data: &[Complex64]) -> Vec<Complex64> {
    let mut out = vec![Complex64::default(); data.len()];
    world.all_reduce_into(data, &mut out[..], SystemOperation::sum());
    out
}

fn norm(a: &[Complex64]) -> f64 {
    a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

/// Largest power of two not exceeding the maximum `|re|` or `|im|` of `a`, or
/// `1.0` for zero/non-finite inputs. Dividing `a` and `band` by this scale
/// keeps mantissa bits exact while preventing overflow in the verification
/// products and Frobenius norm for inputs near `f64::MAX`.
fn power_of_two_scale(a: &[Complex64]) -> f64 {
    let max = a
        .iter()
        .fold(0.0_f64, |acc, x| acc.max(x.re.abs()).max(x.im.abs()));
    if !max.is_finite() || max == 0.0 {
        return 1.0;
    }
    let exp_bits = max.to_bits() & (0x7ff_u64 << 52);
    if exp_bits == 0 {
        max
    } else {
        f64::from_bits(exp_bits)
    }
}

fn verify<T: Element>(
    world: &SimpleCommunicator,
    grid: &Grid<'_>,
    case: Case,
    input: Input,
    output: &Output<T>,
) {
    let context = format!(
        "{case:?} {input:?} {} grid {:?}",
        std::any::type_name::<T>(),
        grid.shape()
    );
    let n = case.n;
    let b = case.band;
    let dist = distribution(grid, case);
    let (rows, cols) = dist.local_shape();
    let ld = rows.max(1);
    let mut gathered = vec![Complex64::default(); n * n];
    for lj in 0..cols {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..rows {
            let i = dist.rows.global_element(li).unwrap();
            let x = output.local[li + lj * ld];
            if i >= j {
                gathered[i + j * n] = x.wide();
            } else {
                assert_eq!(x, sentinel::<T>(), "upper triangle changed: {context}");
            }
        }
    }
    let result = sum(world, &gathered);

    let reflectors = n.saturating_sub(b + 1);
    assert_eq!(output.taus.len(), reflectors.div_ceil(b), "{context}");
    let (r, c) = grid.coords();
    let mut mine = vec![Complex64::default(); reflectors];
    for (panel, taus) in output.taus.iter().enumerate() {
        let column = panel * b;
        let owner = dist.cols.element_owner(column).unwrap() == c as usize;
        let k = if owner { b.min(reflectors - column) } else { 0 };
        assert_eq!(taus.len(), k, "{context}");
        if r == 0 {
            for (i, tau) in taus.iter().enumerate() {
                mine[column + i] = tau.wide();
            }
        }
    }
    let taus = sum(world, &mine);
    assert!(
        result.iter().all(|x| x.re.is_finite() && x.im.is_finite()),
        "non-finite output: {context}"
    );
    assert!(
        taus.iter().all(|t| t.re.is_finite() && t.im.is_finite()),
        "non-finite tau: {context}"
    );
    for (panel, values) in output.taus.iter().enumerate() {
        for (i, tau) in values.iter().enumerate() {
            assert_eq!(tau.wide(), taus[panel * b + i], "replicas: {context}");
        }
    }

    let mut a = vec![Complex64::default(); n * n];
    let mut band = vec![Complex64::default(); n * n];
    let mut q = vec![Complex64::default(); n * n];
    for j in 0..n {
        q[j + j * n] = Complex64::new(1.0, 0.0);
        for i in 0..n {
            a[i + j * n] = entry::<T>(input, case, i, j).wide();
            if i.abs_diff(j) <= b {
                let stored = result[i.max(j) + i.min(j) * n];
                band[i + j * n] = if i >= j { stored } else { stored.conj() };
            }
        }
    }
    let entry_scale = power_of_two_scale(&a);
    for x in a.iter_mut().chain(band.iter_mut()) {
        *x = Complex64::new(x.re / entry_scale, x.im / entry_scale);
    }
    let scale = norm(&a);
    // a <- H^H a H and q <- q H for the reflectors in order.
    let mut m = a.clone();
    for (j, &tau) in taus.iter().enumerate() {
        let head = j + b;
        let mut v = vec![Complex64::default(); n];
        v[head] = Complex64::new(1.0, 0.0);
        v[head + 1..].copy_from_slice(&result[j * n + head + 1..(j + 1) * n]);
        for col in 0..n {
            let dot: Complex64 = (head..n).map(|i| v[i].conj() * m[i + col * n]).sum();
            for i in head..n {
                m[i + col * n] -= tau.conj() * v[i] * dot;
            }
        }
        for target in [&mut m, &mut q] {
            for row in 0..n {
                let dot: Complex64 = (head..n).map(|i| target[row + i * n] * v[i]).sum();
                for i in head..n {
                    target[row + i * n] -= tau * dot * v[i].conj();
                }
            }
        }
    }
    let bound = 100.0 * n as f64 * T::EPS;
    let residual: Vec<_> = m.iter().zip(&band).map(|(x, y)| x - y).collect();
    assert!(
        norm(&residual) <= bound * scale,
        "residual {} > {}: {context}",
        norm(&residual),
        bound * scale
    );
    let mut loss = vec![Complex64::default(); n * n];
    for j in 0..n {
        for i in 0..n {
            loss[i + j * n] = (0..n).map(|l| q[l + i * n].conj() * q[l + j * n]).sum();
        }
        loss[j + j * n] -= 1.0;
    }
    assert!(
        norm(&loss) <= bound,
        "orthogonality {} > {bound}: {context}",
        norm(&loss)
    );

    if input == Input::Diagonal {
        assert!(taus.iter().all(|t| t.norm() == 0.0), "{context}");
        for j in 0..n {
            for i in j..n {
                let expected = entry::<T>(input, case, i, j).wide();
                assert_eq!(result[i + j * n], expected, "{context}");
            }
        }
    }
}

fn bits<T: Element>(values: &[T]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|x| (x.wide().re.to_bits(), x.wide().im.to_bits()))
        .collect()
}

/// `thorough` adds the special inputs and the comparison between worker counts.
fn check<T: Element>(world: &SimpleCommunicator, grid: &Grid<'_>, pool: &Pool, thorough: bool) {
    let cases = [
        // Band width equal to the tile size.
        case(16, 4, 4, 4, true),
        case(11, 4, 4, 4, false),
        // Band width smaller than the tile size.
        case(16, 4, 4, 2, false),
        case(13, 4, 4, 2, false),
        case(7, 2, 2, 1, false),
        // Blocks of several tiles.
        case(15, 4, 8, 2, false),
        // A single tile, so most ranks hold nothing.
        case(5, 8, 8, 2, false),
        // Smaller than the grid; already in band form.
        case(1, 4, 4, 2, true),
        case(2, 4, 4, 1, false),
        // One reflector.
        case(3, 2, 2, 1, false),
    ];
    let mut exec = Exec::new(pool, 3).unwrap();
    for case in cases {
        let output = reduce::<T>(grid, &mut exec, false, case, Input::Random);
        verify(world, grid, case, Input::Random, &output);
    }
    // One reflector with extreme magnitudes:
    // - Large (8e18): the unscaled squared norm and complex reciprocal would
    //   overflow in single precision.
    // - Small (1e-30): the unscaled squared norm would underflow in single
    //   precision.
    // - NearMax (~0.6 * MAX): `|re| + |im|` overflows for complex scalars while
    //   the column norm stays finite.
    let extreme = case(3, 2, 2, 1, false);
    for input in [Input::Large, Input::Small, Input::NearMax] {
        let output = reduce::<T>(grid, &mut exec, false, extreme, input);
        verify(world, grid, extreme, input, &output);
    }
    if !thorough {
        return;
    }
    for input in [Input::ZeroColumns, Input::Banded, Input::Diagonal] {
        for case in [case(13, 4, 4, 4, false), case(13, 4, 4, 2, true)] {
            let output = reduce::<T>(grid, &mut exec, false, case, input);
            verify(world, grid, case, input, &output);
        }
    }

    // Bitwise equality: inline, and 1 and 3 workers, with panel and T factor
    // gangs of one and two members.
    for case in [case(17, 4, 4, 2, false), case(17, 4, 4, 4, false)] {
        let reference = reduce::<T>(grid, &mut exec, true, case, Input::Random);
        verify(world, grid, case, Input::Random, &reference);
        assert_eq!(reference.stats.participants, 1, "{case:?} inline");
        for budget in [2, 4] {
            let mut exec = Exec::new(pool, budget).unwrap();
            let output = reduce::<T>(grid, &mut exec, false, case, Input::Random);
            // A refused team falls back to serial, which would compare inline
            // against inline.
            assert_eq!(
                output.stats.participants,
                budget,
                "{case:?} on rank {}",
                world.rank()
            );
            assert_eq!(
                bits(&output.local),
                bits(&reference.local),
                "{case:?} budget {budget}"
            );
            for (x, y) in output.taus.iter().zip(&reference.taus) {
                assert_eq!(bits(x), bits(y), "{case:?} budget {budget}");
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
