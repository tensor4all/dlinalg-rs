//! Distributed band to tridiagonal test, launched with 1, 2, 4 or 6 ranks
//! under a timeout. `Q T Q^H` is rebuilt from the tridiagonal matrix and the
//! stored reflectors in `Complex64` and compared with the band matrix.

use dlinalg::{
    Axis, BulgeBlocks, Distribution, MatrixMut, TridiagScalar, Tridiagonal, band_to_tridiagonal,
    band_to_tridiagonal_with_pipelines, mpi::Grid, reduction_to_band,
};
use dlinalg_flow::{Fatal, Options};
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: TridiagScalar + std::fmt::Debug {
    const EPS: f64;
    const MAX: f64;
    /// The imaginary part is dropped by real types.
    fn new(re: f64, im: f64) -> Self;
    fn wide(self) -> Complex64;
    fn wide_real(x: Self::Float) -> f64;
}

macro_rules! element {
    ($t:ty, $r:ty, $new:expr, $wide:expr) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            const MAX: f64 = <$r>::MAX as f64;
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
    /// Task block and distribution block of the band; `None` for the default.
    chunk: Option<usize>,
    dealt: Option<usize>,
    /// Whether rank (0, 0) holds the first block; otherwise the last rank does.
    first_source: bool,
}

const fn case(
    (n, tile, block, band): (usize, usize, usize, usize),
    chunk: usize,
    dealt: usize,
    first_source: bool,
) -> Case {
    Case {
        n,
        tile,
        block,
        band,
        chunk: Some(chunk),
        dealt: Some(dealt),
        first_source,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Random,
    /// Some rows and columns are zero.
    ZeroColumns,
    /// Already tridiagonal, with complex subdiagonal.
    Tridiagonal,
    Diagonal,
    /// Entries whose squares overflow or underflow in single precision.
    Large,
    Small,
}

/// Entry of the Hermitian band matrix, from a fixed pseudo-random sequence.
fn entry<T: Element>(input: Input, case: Case, i: usize, j: usize) -> T {
    let (row, col) = (i.max(j), i.min(j));
    let zero = row - col > case.band
        || match input {
            Input::Random | Input::Large | Input::Small => false,
            Input::ZeroColumns => [0, 3, 4].contains(&row) || [0, 3, 4].contains(&col),
            Input::Tridiagonal => row - col > 1,
            Input::Diagonal => row != col,
        };
    if zero {
        return T::ZERO;
    }
    let value = |salt: u64| {
        let mut x = (row as u64 * 1009 + col as u64 + salt).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (x >> 40) as f64 / (1u64 << 24) as f64 - 0.5
    };
    let scale = match input {
        Input::Large => 1e30,
        Input::Small => 1e-30,
        _ => 1.0,
    };
    let re = value(1) * scale;
    let im = if row == col {
        0.0
    } else {
        value(77_777) * scale
    };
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
) -> Tridiagonal<T> {
    let dist = distribution(grid, case);
    let (rows, cols) = dist.local_shape();
    let ld = rows.max(1);
    let mut local = vec![sentinel::<T>(); ld * cols];
    for lj in 0..cols {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..rows {
            let i = dist.rows.global_element(li).unwrap();
            if i >= j && i - j <= case.band {
                local[li + lj * ld] = entry(input, case, i, j);
            }
        }
    }
    let before = bits(&local);
    let options = Options {
        serial,
        ..Options::default()
    };
    let matrix = MatrixMut::from_scalapack(dist, &mut local, ld);
    let blocks = BulgeBlocks {
        chunk: case.chunk,
        distributed: case.dealt,
    };
    let result = band_to_tridiagonal(exec, options, grid, &matrix, case.band, blocks).unwrap();
    assert_eq!(bits(&local), before, "input changed: {case:?}");
    result
}

fn sum(world: &SimpleCommunicator, data: &[Complex64]) -> Vec<Complex64> {
    let mut out = vec![Complex64::default(); data.len()];
    world.all_reduce_into(data, &mut out[..], SystemOperation::sum());
    out
}

fn norm(a: &[Complex64]) -> f64 {
    a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn gather<T: Element>(
    world: &SimpleCommunicator,
    dist: Distribution,
    local: impl Fn(usize, usize) -> T,
) -> Vec<Complex64> {
    let n = dist.rows.len();
    let (rows, cols) = dist.local_shape();
    let mut out = vec![Complex64::default(); n * n];
    for lj in 0..cols {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..rows {
            let i = dist.rows.global_element(li).unwrap();
            out[i + j * n] = local(li, lj).wide();
        }
    }
    sum(world, &out)
}

/// `a <- H a` for `H = I - tau v v^H`, `v` starting at `head`.
fn apply(a: &mut [Complex64], n: usize, head: usize, v: &[Complex64], tau: Complex64) {
    for col in 0..n {
        let column = &mut a[col * n + head..col * n + head + v.len()];
        let dot: Complex64 = v.iter().zip(column.iter()).map(|(v, a)| v.conj() * a).sum();
        for (a, v) in column.iter_mut().zip(v) {
            *a -= tau * v * dot;
        }
    }
}

/// `a <- a H^H`.
fn apply_right(a: &mut [Complex64], n: usize, head: usize, v: &[Complex64], tau: Complex64) {
    for row in 0..n {
        let dot: Complex64 = v
            .iter()
            .enumerate()
            .map(|(i, v)| a[row + (head + i) * n] * v)
            .sum();
        for (i, v) in v.iter().enumerate() {
            a[row + (head + i) * n] -= tau.conj() * dot * v.conj();
        }
    }
}

fn verify<T: Element>(
    world: &SimpleCommunicator,
    grid: &Grid<'_>,
    case: Case,
    input: Input,
    output: &Tridiagonal<T>,
) {
    let context = format!(
        "{case:?} {input:?} {} grid {:?}",
        std::any::type_name::<T>(),
        grid.shape()
    );
    let n = case.n;
    let b = case.band;
    let dist = distribution(grid, case);
    assert_eq!(output.diagonal.len(), n, "{context}");
    assert_eq!(output.off_diagonal.len(), n.saturating_sub(1), "{context}");
    // d and e are the same on every rank.
    let de: Vec<f64> = output
        .diagonal
        .iter()
        .chain(&output.off_diagonal)
        .map(|&x| T::wide_real(x))
        .collect();
    let mut root = de.clone();
    world.process_at_rank(0).broadcast_into(&mut root[..]);
    assert_eq!(de, root, "replicas: {context}");

    let reflectors = output.reflectors.local();
    let v = gather::<T>(world, dist, |i, j| reflectors[(i, j)]);

    let mut t = vec![Complex64::default(); n * n];
    for j in 0..n {
        t[j + j * n] = de[j].into();
        if j + 1 < n {
            t[j + 1 + j * n] = de[n + j].into();
            t[j + (j + 1) * n] = de[n + j].into();
        }
    }
    let mut q = vec![Complex64::default(); n * n];
    for j in 0..n {
        q[j + j * n] = 1.0.into();
    }
    // The reflectors in reverse order of generation.
    let sweeps = n.saturating_sub(if T::COMPLEX { 1 } else { 2 });
    let mut used = vec![false; n * n];
    for s in (0..sweeps).rev() {
        let steps = if b == 1 || s + 2 == n {
            1
        } else {
            (n - s - 2).div_ceil(b)
        };
        for k in (0..steps).rev() {
            let head = s + 1 + k * b;
            let len = b.min(n - head);
            let row = (s / b + k) * b;
            let tau = v[row + s * n];
            let mut reflector = vec![Complex64::from(1.0); len];
            reflector[1..].copy_from_slice(&v[row + 1 + s * n..row + len + s * n]);
            used[row + s * n..row + len + s * n].fill(true);
            apply(&mut t, n, head, &reflector, tau);
            apply_right(&mut t, n, head, &reflector, tau);
            apply(&mut q, n, head, &reflector, tau);
        }
    }
    for (x, used) in v.iter().zip(used) {
        assert!(used || x.norm() == 0.0, "stray reflector entry: {context}");
    }

    let mut a = vec![Complex64::default(); n * n];
    for j in 0..n {
        for i in 0..n {
            a[i + j * n] = entry::<T>(input, case, i, j).wide();
        }
    }
    let scale = norm(&a);
    let bound = 100.0 * n as f64 * T::EPS;
    let residual: Vec<_> = t.iter().zip(&a).map(|(x, y)| x - y).collect();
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
}

fn bits<T: Element>(values: &[T]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|x| (x.wide().re.to_bits(), x.wide().im.to_bits()))
        .collect()
}

/// Every output of this rank, as bits.
fn all_bits<T: Element>(output: &Tridiagonal<T>) -> Vec<(u64, u64)> {
    let reflectors = output.reflectors.local();
    let mut values: Vec<(u64, u64)> = output
        .diagonal
        .iter()
        .chain(&output.off_diagonal)
        .map(|&x| (T::wide_real(x).to_bits(), 0))
        .collect();
    for j in 0..reflectors.ncols() {
        for i in 0..reflectors.nrows() {
            values.extend(bits(&[reflectors[(i, j)]]));
        }
    }
    values
}

/// `thorough` adds the special inputs and the comparison between modes.
fn check<T: Element>(world: &SimpleCommunicator, grid: &Grid<'_>, pool: &Pool, thorough: bool) {
    let cases = [
        // Band width equal to the tile size; blocks of one band width.
        case((16, 4, 4, 4), 4, 4, true),
        case((19, 4, 4, 4), 6, 6, false),
        // Band width two, with steps across blocks and ranks.
        case((17, 4, 4, 2), 2, 2, false),
        case((18, 4, 8, 2), 3, 6, false),
        case((23, 4, 4, 2), 4, 8, true),
        // Band width one.
        case((9, 4, 4, 1), 1, 1, false),
        case((8, 2, 2, 1), 3, 3, true),
        // All in one block, and smaller than one tile.
        case((5, 8, 8, 2), 16, 16, false),
        case((7, 8, 8, 4), 4, 4, false),
        // Smaller than the grid and than the band.
        case((0, 4, 4, 2), 2, 2, true),
        case((1, 4, 4, 2), 2, 2, false),
        case((2, 4, 4, 2), 2, 2, false),
        case((3, 2, 2, 1), 1, 1, false),
        case((3, 4, 4, 4), 4, 4, false),
        // Default blocks.
        Case {
            chunk: None,
            dealt: None,
            ..case((70, 8, 8, 4), 4, 4, false)
        },
    ];
    let mut exec = Exec::new(pool, 3).unwrap();
    for case in cases {
        let output = reduce::<T>(grid, &mut exec, false, case, Input::Random);
        verify(world, grid, case, Input::Random, &output);
    }
    if !thorough {
        return;
    }
    for input in [
        Input::ZeroColumns,
        Input::Tridiagonal,
        Input::Diagonal,
        Input::Large,
        Input::Small,
    ] {
        // Only single precision overflows here.
        if T::EPS < 1e-10 && matches!(input, Input::Large | Input::Small) {
            continue;
        }
        for case in [
            case((13, 4, 4, 4), 4, 4, false),
            case((13, 4, 4, 2), 2, 4, true),
        ] {
            let output = reduce::<T>(grid, &mut exec, false, case, input);
            verify(world, grid, case, input, &output);
        }
    }

    // Bitwise equality between execution modes. Inline, every task runs as it
    // is submitted, which is the sequential order of the sweeps.
    for case in [
        case((21, 4, 4, 2), 2, 4, false),
        case((22, 4, 4, 4), 5, 5, false),
    ] {
        let reference = reduce::<T>(grid, &mut exec, true, case, Input::Random);
        verify(world, grid, case, Input::Random, &reference);
        assert_eq!(reference.stats.participants, 1, "{case:?} inline");
        let reference = all_bits(&reference);
        for budget in [2, 4] {
            let mut exec = Exec::new(pool, budget).unwrap();
            // Repeated, for different schedules.
            for _ in 0..3 {
                let output = reduce::<T>(grid, &mut exec, false, case, Input::Random);
                // A refused team falls back to serial, which would compare
                // inline against inline.
                assert_eq!(
                    output.stats.participants,
                    budget,
                    "{case:?} on rank {}",
                    world.rank()
                );
                assert_eq!(all_bits(&output), reference, "{case:?} budget {budget}");
            }
            // Mixed execution across ranks: even ranks run inline while odd
            // ranks run on a team of `budget` participants, compared bitwise.
            if world.size() > 1 {
                let mixed_serial = world.rank() % 2 == 0;
                let expected_participants = if mixed_serial { 1 } else { budget };
                let output = reduce::<T>(grid, &mut exec, mixed_serial, case, Input::Random);
                assert_eq!(
                    output.stats.participants,
                    expected_participants,
                    "{case:?} mixed on rank {}",
                    world.rank()
                );
                assert_eq!(
                    all_bits(&output),
                    reference,
                    "{case:?} mixed budget {budget}"
                );
            }
        }
    }

    // The result of the reduction to band form is accepted as it stands.
    let case = case((20, 4, 4, 2), 2, 4, false);
    // A dense input for it.
    let dense = Case {
        band: case.n,
        ..case
    };
    let dist = distribution(grid, case);
    let (rows, cols) = dist.local_shape();
    let ld = rows.max(1);
    let mut local = vec![T::ZERO; ld * cols];
    for lj in 0..cols {
        let j = dist.cols.global_element(lj).unwrap();
        for li in 0..rows {
            let i = dist.rows.global_element(li).unwrap();
            local[li + lj * ld] = entry(Input::Random, dense, i, j);
        }
    }
    let mut matrix = MatrixMut::from_scalapack(dist, &mut local, ld);
    reduction_to_band(&mut exec, Options::default(), grid, &mut matrix, case.band);
    let output = band_to_tridiagonal(
        &mut exec,
        Options::default(),
        grid,
        &matrix,
        case.band,
        BulgeBlocks {
            chunk: case.chunk,
            distributed: case.dealt,
        },
    )
    .unwrap();
    // Its band is a unitary transform of the input: compare the invariants
    // trace and Frobenius norm.
    let full = gather::<T>(world, dist, |li, lj| {
        let i = dist.rows.global_element(li).unwrap();
        let j = dist.cols.global_element(lj).unwrap();
        entry(Input::Random, dense, i, j)
    });
    let trace: f64 = (0..case.n).map(|i| full[i + i * case.n].re).sum();
    let d = output.diagonal.iter().map(|&x| T::wide_real(x));
    let e = output.off_diagonal.iter().map(|&x| T::wide_real(x));
    let bound = 100.0 * case.n as f64 * T::EPS * norm(&full);
    assert!((d.clone().sum::<f64>() - trace).abs() <= bound * case.n as f64);
    let squares = d.map(|x| x * x).sum::<f64>() + 2.0 * e.map(|x| x * x).sum::<f64>();
    assert!((squares.sqrt() - norm(&full)).abs() <= bound);
}

/// Fixed near-`MAX` regression check for `TridiagScalar::larfg`, where
/// `beta` is representable while unscaled `beta - re` and `re - beta` overflow.
fn check_larfg_near_limit<T: Element>() {
    let cases: [Vec<T>; 3] = [
        vec![
            T::new(0.75 * T::MAX, 0.125 * T::MAX),
            T::new(0.125 * T::MAX, -0.125 * T::MAX),
        ],
        vec![
            T::new(0.55 * T::MAX, -0.55 * T::MAX),
            T::new(0.25 * T::MAX, 0.25 * T::MAX),
        ],
        vec![
            T::new(-0.75 * T::MAX, 0.25 * T::MAX),
            T::new(0.2 * T::MAX, -0.15 * T::MAX),
        ],
    ];
    for orig in cases {
        let mut x = orig.clone();
        let tau = T::larfg(&mut x);
        let tau_w = tau.wide();
        let beta_w = x[0].wide();
        let tail_w = x[1].wide();
        assert!(
            tau_w.re.is_finite() && tau_w.im.is_finite() && (tau_w.re != 0.0 || tau_w.im != 0.0)
        );
        assert!(beta_w.re.is_finite() && beta_w.im == 0.0);
        assert!(
            tail_w.re.is_finite()
                && tail_w.im.is_finite()
                && (tail_w.re != 0.0 || tail_w.im != 0.0)
        );

        let scale = f64::from_bits(T::MAX.to_bits() & (0x7ff_u64 << 52));
        let orig_s: Vec<Complex64> = orig
            .iter()
            .map(|&z| {
                let w = z.wide();
                Complex64::new(w.re / scale, w.im / scale)
            })
            .collect();
        let beta_s = Complex64::new(beta_w.re / scale, 0.0);
        let v = [Complex64::new(1.0, 0.0), tail_w];
        let vhx = v[0].conj() * orig_s[0] + v[1].conj() * orig_s[1];
        let factor = tau_w.conj() * vhx;
        let x_norm = norm(&orig_s);
        let tol = 16.0 * T::EPS;
        assert!(((orig_s[0] - factor * v[0]) - beta_s).norm() <= tol * x_norm);
        assert!((orig_s[1] - factor * v[1]).norm() <= tol * x_norm);
        let v_norm_sq = v[0].norm_sqr() + v[1].norm_sqr();
        assert!((2.0 * tau_w.re - tau_w.norm_sqr() * v_norm_sq).abs() <= tol);
    }
}

/// Full-reduction regression for the real 3x3 band-2 matrix with first-column
/// tail `[0.25, 0.125]` and trailing block `0.75 * MAX * I`. Unscaled
/// `tau * A * v` overflows even though the trailing block is invariant under
/// the reflector and the reduced tridiagonal matrix is representable.
fn check_near_max_trailing_block<T: Element>(
    world: &SimpleCommunicator,
    grid: &Grid<'_>,
    pool: &Pool,
) {
    assert!(!T::COMPLEX);
    let big = 0.75 * T::MAX;
    let tail0 = 0.25_f64;
    let tail1 = 0.125_f64;
    let expected_off0 = -(tail0 * tail0 + tail1 * tail1).sqrt();

    let mut exec = Exec::new(pool, 2).unwrap();
    for test_case in [
        case((3, 2, 2, 2), 2, 2, true),
        case((3, 4, 4, 2), 2, 2, false),
        case((3, 4, 4, 2), 4, 4, true),
    ] {
        let dist = distribution(grid, test_case);
        let (rows, cols) = dist.local_shape();
        let ld = rows.max(1);
        let mut local = vec![sentinel::<T>(); ld * cols];
        for lj in 0..cols {
            let j = dist.cols.global_element(lj).unwrap();
            for li in 0..rows {
                let i = dist.rows.global_element(li).unwrap();
                if i >= j && i - j <= test_case.band {
                    let val = match (i, j) {
                        (0, 0) | (2, 1) => 0.0,
                        (1, 0) => tail0,
                        (2, 0) => tail1,
                        (1, 1) | (2, 2) => big,
                        _ => unreachable!(),
                    };
                    local[li + lj * ld] = T::new(val, 0.0);
                }
            }
        }
        let matrix = MatrixMut::from_scalapack(dist, &mut local, ld);
        let blocks = BulgeBlocks {
            chunk: test_case.chunk,
            distributed: test_case.dealt,
        };
        let out = band_to_tridiagonal(
            &mut exec,
            Options::default(),
            grid,
            &matrix,
            test_case.band,
            blocks,
        )
        .unwrap();

        let d: Vec<f64> = out.diagonal.iter().map(|&x| T::wide_real(x)).collect();
        let e: Vec<f64> = out.off_diagonal.iter().map(|&x| T::wide_real(x)).collect();
        assert_eq!(d.len(), 3);
        assert_eq!(e.len(), 2);
        for &x in d.iter().chain(&e) {
            assert!(
                x.is_finite(),
                "non-finite tridiagonal entry: d={d:?} e={e:?}"
            );
        }
        let refl = out.reflectors.local();
        for j in 0..refl.ncols() {
            for i in 0..refl.nrows() {
                let w = refl[(i, j)].wide();
                assert!(w.re.is_finite() && w.im.is_finite(), "non-finite reflector");
            }
        }
        // Replicas agree across all ranks.
        let mut root_d = d.clone();
        let mut root_e = e.clone();
        world.process_at_rank(0).broadcast_into(&mut root_d[..]);
        world.process_at_rank(0).broadcast_into(&mut root_e[..]);
        assert_eq!(d, root_d);
        assert_eq!(e, root_e);

        assert_eq!(d[0], 0.0, "d[0] changed: {d:?}");
        let off0_tol = 100.0 * 3.0 * T::EPS * expected_off0.abs();
        assert!(
            (e[0] - expected_off0).abs() <= off0_tol,
            "e[0]={} expected={expected_off0}",
            e[0]
        );
        // Trailing 2x2 block 0.75 * MAX * I is unchanged within tolerance.
        let big_tol = 100.0 * 3.0 * T::EPS * big;
        assert!((d[1] - big).abs() <= big_tol, "d[1]={} big={big}", d[1]);
        assert!((d[2] - big).abs() <= big_tol, "d[2]={} big={big}", d[2]);
        assert!(e[1].abs() <= big_tol, "e[1]={} big_tol={big_tol}", e[1]);
    }
}

/// Exercise MPI pipeline setup errors across ranks without panicking locally
/// or leaving any peer hanging in a subsequent collective.
fn check_pipeline_setup_error(world: &SimpleCommunicator, grid: &Grid<'_>, pool: &Pool) {
    let test_case = case((8, 4, 4, 2), 2, 2, true);
    let dist = distribution(grid, test_case);
    let (rows, cols) = dist.local_shape();
    let ld = rows.max(1);
    let mut local = vec![0.0_f64; ld * cols];
    let matrix = MatrixMut::from_scalapack(dist, &mut local, ld);
    let blocks = BulgeBlocks {
        chunk: test_case.chunk,
        distributed: test_case.dealt,
    };
    let mut exec = Exec::new(pool, 2).unwrap();
    let rank = world.rank();

    // 1. Asymmetric pipeline count: rank 0 asks for 0 pipelines (invalid),
    //    peers ask for 2. Every rank must return Err without entering
    //    MPI_Comm_dup or any subsequent collective alone.
    let err = grid
        .prepare_full_pipelines(if rank == 0 { 0 } else { 2 })
        .err()
        .expect("asymmetric zero full-pipeline count must fail on all ranks");
    assert!(!err.to_string().is_empty());

    let err = band_to_tridiagonal_with_pipelines(
        &mut exec,
        Options::default(),
        grid,
        &matrix,
        test_case.band,
        blocks,
        |grid, f| grid.pipelines(f, if rank == 0 { 0 } else { 2 }),
    )
    .expect_err("asymmetric zero pipeline count must fail on all ranks");
    assert!(!err.to_string().is_empty());

    // 2. Rank-local setup failure after duplicating pipelines: simulates an
    //    error on rank 0 while peers succeed. Coordination must prevent peers
    //    from entering the band_to_tridiagonal collectives.
    let err = band_to_tridiagonal_with_pipelines(
        &mut exec,
        Options::default(),
        grid,
        &matrix,
        test_case.band,
        blocks,
        |grid, f| {
            let pipelines = grid.pipelines(f, 2)?;
            if rank == 0 {
                Err(Fatal::new("simulated rank-0 pipeline setup failure"))
            } else {
                Ok(pipelines)
            }
        },
    )
    .expect_err("rank-local pipeline setup failure must fail on all ranks");
    assert!(!err.to_string().is_empty());

    // 3. Too few full-grid pipelines on all ranks (1 < 2).
    let err = band_to_tridiagonal_with_pipelines(
        &mut exec,
        Options::default(),
        grid,
        &matrix,
        test_case.band,
        blocks,
        |grid, f| grid.pipelines(f, 1),
    )
    .expect_err("single pipeline must fail on all ranks");
    assert!(!err.to_string().is_empty());

    // Confirm no peer is stuck and subsequent collectives succeed cleanly.
    world.barrier();
    let ok = band_to_tridiagonal(
        &mut exec,
        Options::default(),
        grid,
        &matrix,
        test_case.band,
        blocks,
    )
    .expect("normal reduction after coordinated setup failure must succeed");
    assert_eq!(ok.diagonal.len(), test_case.n);
}

fn main() {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let world = universe.world();
    let (r, c) = match world.size() {
        1 => (1, 1),
        2 => (1, 2),
        4 => (2, 2),
        6 => (2, 3),
        n => panic!("unsupported MPI size {n}"),
    };
    let grid = Grid::new(&universe, r, c).unwrap();
    // MPI guarantees MPI_TAG_UB >= 32767; band_to_tridiagonal keeps a safety
    // margin below this bound.
    assert!(
        grid.tag_upper_bound() >= 32_767,
        "unexpected MPI_TAG_UB {}",
        grid.tag_upper_bound()
    );
    let pool = Pool::builder()
        .threads(4)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    check_pipeline_setup_error(&world, &grid, &pool);
    check_near_max_trailing_block::<f32>(&world, &grid, &pool);
    check_near_max_trailing_block::<f64>(&world, &grid, &pool);
    check_larfg_near_limit::<f32>();
    check_larfg_near_limit::<f64>();
    check_larfg_near_limit::<Complex32>();
    check_larfg_near_limit::<Complex64>();
    check::<f32>(&world, &grid, &pool, true);
    check::<f64>(&world, &grid, &pool, true);
    check::<Complex32>(&world, &grid, &pool, true);
    check::<Complex64>(&world, &grid, &pool, true);
}
