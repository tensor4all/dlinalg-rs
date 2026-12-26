//! Distributed standard and generalized Hermitian eigensolver test, launched
//! with 1, 4 or 6 ranks under a timeout.

use std::{fmt::Debug, ops::Range};

use colmat::{MatRef, Par, Side};
use dlinalg::{
    Axis, CholeskyScalar, Distribution, EigenvectorScalar, GeneralizedEigensolverError, MatrixMut,
    hermitian_eigensolver, hermitian_generalized_eigensolver,
    hermitian_generalized_eigensolver_factorized, mpi::Grid,
};
use dlinalg_flow::Options;
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: EigenvectorScalar + CholeskyScalar + Default + Debug + 'static {
    const EPS: f64;
    fn new(re: f64, im: f64) -> Self;
    fn wide(self) -> Complex64;
    fn wide_real(x: Self::Float) -> f64;
}

macro_rules! element {
    ($t:ty, $r:ty, $new:expr, $wide:expr) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            fn new(re: f64, im: f64) -> Self {
                let f: fn($r, $r) -> $t = $new;
                f(re as $r, im as $r)
            }
            fn wide(self) -> Complex64 {
                let f: fn($t) -> Complex64 = $wide;
                f(self)
            }
            fn wide_real(x: Self::Float) -> f64 {
                let f: fn($r) -> f64 = |v| v as f64;
                f(x)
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
enum Kind {
    Random,
    Identity,
    PositiveDefinite,
    Indefinite(usize),
}

/// A seeded value in `[-0.5, 0.5)`.
fn random(i: usize, j: usize, salt: u64) -> f64 {
    let mut x = (i as u64) << 32 ^ j as u64 ^ salt << 48 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

/// Entry of a Hermitian matrix, or NaN above the diagonal for local input.
fn entry<T: Element>(kind: Kind, n: usize, i: usize, j: usize) -> T {
    if i < j {
        return T::new(f64::NAN, f64::NAN);
    }
    let (row, col) = (i, j);
    match kind {
        Kind::Identity => T::new(f64::from(u8::from(row == col)), 0.0),
        Kind::Random => {
            let re = random(row, col, 1);
            let im = if row == col { 0.0 } else { random(row, col, 2) };
            T::new(re, im)
        }
        Kind::PositiveDefinite | Kind::Indefinite(_) => {
            if row == col {
                let value = match kind {
                    Kind::Indefinite(p) if row == p => -1.0,
                    _ => n as f64 + 1.0 + random(row, col, 3),
                };
                T::new(value, 0.0)
            } else {
                T::new(random(row, col, 3), random(row, col, 4))
            }
        }
    }
}

fn dense<T: Element>(kind: Kind, n: usize) -> Vec<Complex64> {
    let mut data = vec![Complex64::default(); n * n];
    for j in 0..n {
        for i in 0..n {
            let value = if i < j {
                let lower = entry::<T>(kind, n, j, i);
                let mut x = lower.wide();
                x.im = -x.im;
                x
            } else {
                entry::<T>(kind, n, i, j).wide()
            };
            data[i + j * n] = value;
        }
    }
    data
}

#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    tile: usize,
    block: usize,
    source: (usize, usize),
}

fn distribution(grid: &Grid<'_>, case: Case) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |ranks: i32, rank: i32, source: usize| {
        Axis::new(
            case.n,
            case.block,
            case.tile,
            ranks as usize,
            rank as usize,
            source,
            0,
        )
    };
    Distribution {
        rows: axis(nr, r, case.source.0),
        cols: axis(nc, c, case.source.1),
    }
}

fn local<T: Element>(dist: Distribution, kind: Kind, ld: usize, n: usize) -> Vec<T> {
    let (rows, cols) = dist.local_shape();
    let mut data = vec![T::default(); ld * cols];
    for j in 0..cols {
        let gj = dist.cols.global_element(j).expect("local column");
        for i in 0..rows {
            let gi = dist.rows.global_element(i).expect("local row");
            data[i + j * ld] = entry::<T>(kind, n, gi, gj);
        }
    }
    data
}

fn nan_local<T: Element>(dist: Distribution, ld: usize) -> Vec<T> {
    let (_, cols) = dist.local_shape();
    vec![T::new(f64::NAN, f64::NAN); ld * cols]
}

fn gather<T: Element>(
    world: &SimpleCommunicator,
    dist: Distribution,
    data: &[T],
    ld: usize,
) -> Vec<Complex64> {
    let n = dist.rows.len();
    if n == 0 {
        return Vec::new();
    }
    let (rows, cols) = dist.local_shape();
    let mut send = vec![Complex64::default(); n * n];
    for j in 0..cols {
        let gj = dist.cols.global_element(j).expect("local column");
        for i in 0..rows {
            let gi = dist.rows.global_element(i).expect("local row");
            send[gi + gj * n] = data[i + j * ld].wide();
        }
    }
    let mut all = vec![Complex64::default(); n * n];
    world.all_reduce_into(&send[..], &mut all[..], SystemOperation::sum());
    all
}

fn norm(a: &[Complex64]) -> f64 {
    a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn dense_bits(a: &[Complex64]) -> Vec<(u64, u64)> {
    a.iter().map(|x| (x.re.to_bits(), x.im.to_bits())).collect()
}

fn assert_same_on_all_ranks(world: &SimpleCommunicator, values: &[f64], what: &str) {
    if values.is_empty() {
        return;
    }
    let bits: Vec<u64> = values
        .iter()
        .flat_map(|x| [x.to_bits(), !x.to_bits()])
        .collect();
    let mut largest = vec![0; bits.len()];
    world.all_reduce_into(&bits[..], &mut largest[..], SystemOperation::max());
    assert_eq!(bits, largest, "{what}: ranks disagree");
}

/// Residual `A Z - B Z Lambda` and orthogonality `Z^H B Z - I` on `columns`.
#[allow(clippy::too_many_arguments)]
fn check_solution(
    n: usize,
    columns: Range<usize>,
    a: &[Complex64],
    b: Option<&[Complex64]>,
    z: &[Complex64],
    values: &[f64],
    eps: f64,
    what: &str,
) {
    assert_eq!(values.len(), n, "{what}: eigenvalue count");
    assert!(
        values.windows(2).all(|x| x[0] <= x[1]),
        "{what}: eigenvalues unsorted"
    );
    let bound = 100.0 * n as f64 * eps;
    let at = |m: &[Complex64], i: usize, j: usize| m[i + j * n];
    let mut residual = 0.0;
    for j in columns.clone() {
        for i in 0..n {
            let az: Complex64 = (0..n).map(|k| at(a, i, k) * at(z, k, j)).sum();
            let bz: Complex64 = match b {
                Some(b) => (0..n).map(|k| at(b, i, k) * at(z, k, j)).sum(),
                None => at(z, i, j),
            };
            residual += (az - values[j] * bz).norm_sqr();
        }
    }
    let input_norm = match b {
        Some(b) => norm(a).max(norm(b)),
        None => norm(a),
    };
    assert!(
        residual.sqrt() <= bound * input_norm,
        "{what}: residual {} above {}",
        residual.sqrt(),
        bound * input_norm
    );

    let cols: Vec<usize> = columns.collect();
    let mut loss = 0.0;
    for (jj, &j) in cols.iter().enumerate() {
        for (ll, &l) in cols.iter().enumerate() {
            let dot: Complex64 = (0..n)
                .map(|i| {
                    let bz = match b {
                        Some(b) => (0..n).map(|k| at(b, i, k) * at(z, k, l)).sum(),
                        None => at(z, i, l),
                    };
                    at(z, i, j).conj() * bz
                })
                .sum();
            let expected = if jj == ll { 1.0 } else { 0.0 };
            loss += (dot - expected).norm_sqr();
        }
    }
    assert!(
        loss.sqrt() <= bound,
        "{what}: orthogonality {} above {bound}",
        loss.sqrt()
    );
}

fn check_colmat(
    n: usize,
    a: &[Complex64],
    b: Option<&[Complex64]>,
    values: &[f64],
    eps: f64,
    what: &str,
) {
    if n == 0 {
        return;
    }
    let a_mat = MatRef::from_column_major_slice(a, n, n);
    let reference = match b {
        Some(b) => {
            let b_mat = MatRef::from_column_major_slice(b, n, n);
            a_mat
                .self_adjoint_generalized_eigenvalues(b_mat, Par::Seq)
                .expect("reference generalized eigendecomposition")
        }
        None => a_mat
            .self_adjoint_eigenvalues(Side::Lower, Par::Seq)
            .expect("reference eigendecomposition"),
    };
    let input_norm = match b {
        Some(b) => norm(a).max(norm(b)),
        None => norm(a),
    };
    let diff: f64 = values
        .iter()
        .zip(&reference)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    let bound = 100.0 * n as f64 * eps;
    assert!(
        diff <= bound * input_norm,
        "{what}: eigenvalues differ from colmat by {diff} above {}",
        bound * input_norm
    );
}

fn serial() -> Options {
    Options {
        serial: true,
        ..Options::default()
    }
}

fn standard<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    case: Case,
    kind: Kind,
    columns: Range<usize>,
    options: Options,
) -> (Vec<f64>, Vec<Complex64>) {
    let dist = distribution(grid, case);
    let (rows, _) = dist.local_shape();
    let ld = rows.max(1);
    let mut a = local::<T>(dist, kind, ld, case.n);
    let mut z = nan_local::<T>(dist, ld);
    let result = {
        let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, ld);
        let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, ld);
        hermitian_eigensolver(exec, options, grid, &mut matrix_a, &mut matrix_z, columns)
            .expect("standard eigensolver")
    };
    let values: Vec<f64> = result
        .eigenvalues
        .iter()
        .map(|&x| T::wide_real(x))
        .collect();
    let z_dense = gather(&SimpleCommunicator::world(), dist, &z, ld);
    (values, z_dense)
}

/// Full generalized solve, returning also the factorized `B` left in `b`.
fn generalized_full<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    case: Case,
    a_kind: Kind,
    b_kind: Kind,
    columns: Range<usize>,
    options: Options,
) -> (Vec<f64>, Vec<Complex64>, Vec<T>, usize, Distribution) {
    let dist = distribution(grid, case);
    let (rows, _) = dist.local_shape();
    let ld = rows.max(1);
    let mut a = local::<T>(dist, a_kind, ld, case.n);
    let mut b = local::<T>(dist, b_kind, ld, case.n);
    let mut z = nan_local::<T>(dist, ld);
    let result = {
        let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, ld);
        let mut matrix_b = MatrixMut::from_scalapack(dist, &mut b, ld);
        let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, ld);
        hermitian_generalized_eigensolver(
            exec,
            options,
            grid,
            &mut matrix_a,
            &mut matrix_b,
            &mut matrix_z,
            columns,
        )
        .expect("generalized eigensolver")
    };
    let values: Vec<f64> = result
        .eigenvalues
        .iter()
        .map(|&x| T::wide_real(x))
        .collect();
    let z_dense = gather(&SimpleCommunicator::world(), dist, &z, ld);
    (values, z_dense, b, ld, dist)
}

#[allow(clippy::too_many_arguments)]
fn generalized_factorized<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    case: Case,
    a_kind: Kind,
    mut b: Vec<T>,
    ld: usize,
    columns: Range<usize>,
    options: Options,
) -> (Vec<f64>, Vec<Complex64>, Vec<T>) {
    let dist = distribution(grid, case);
    let mut a = local::<T>(dist, a_kind, ld, case.n);
    let mut z = nan_local::<T>(dist, ld);
    let result = {
        let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, ld);
        let mut matrix_b = MatrixMut::from_scalapack(dist, &mut b, ld);
        let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, ld);
        hermitian_generalized_eigensolver_factorized(
            exec,
            options,
            grid,
            &mut matrix_a,
            &mut matrix_b,
            &mut matrix_z,
            columns,
        )
        .expect("factorized generalized eigensolver")
    };
    let values: Vec<f64> = result
        .eigenvalues
        .iter()
        .map(|&x| T::wide_real(x))
        .collect();
    let z_dense = gather(&SimpleCommunicator::world(), dist, &z, ld);
    (values, z_dense, b)
}

fn bits<T: Element>(data: &[T]) -> Vec<(u64, u64)> {
    data.iter()
        .map(|x| {
            let x = x.wide();
            (x.re.to_bits(), x.im.to_bits())
        })
        .collect()
}

fn scalar<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, parallel: bool) {
    let world = SimpleCommunicator::world();
    let (nr, nc) = grid.shape();
    let last = (nr as usize - 1, nc as usize - 1);
    let main = Case {
        n: 7,
        tile: 3,
        block: 3,
        source: last,
    };
    let small = Case {
        n: 1,
        tile: 2,
        block: 2,
        source: last,
    };
    let extra = Case {
        n: 7,
        tile: 3,
        block: 3,
        source: last,
    };
    let name = std::any::type_name::<T>();

    // Standard random Hermitian, full spectrum.
    let std_a = dense::<T>(Kind::Random, main.n);
    let (std_values, std_z) = standard::<T>(grid, exec, main, Kind::Random, 0..main.n, serial());
    assert_same_on_all_ranks(&world, &std_values, &format!("standard {name}"));
    let what = format!("standard {name} n={} grid={:?}", main.n, grid.shape());
    check_solution(
        main.n,
        0..main.n,
        &std_a,
        None,
        &std_z,
        &std_values,
        T::EPS,
        &what,
    );
    check_colmat(main.n, &std_a, None, &std_values, T::EPS, &what);

    // Smaller than the grid, source rank other than (0, 0) on multi-rank grids.
    let small_a = dense::<T>(Kind::Random, small.n);
    let (values, z) = standard::<T>(grid, exec, small, Kind::Random, 0..small.n, serial());
    let what = format!("standard small {name} grid={:?}", grid.shape());
    check_solution(
        small.n,
        0..small.n,
        &small_a,
        None,
        &z,
        &values,
        T::EPS,
        &what,
    );
    check_colmat(small.n, &small_a, None, &values, T::EPS, &what);

    // Degenerate standard spectrum.
    let identity = dense::<T>(Kind::Identity, extra.n);
    let (values, z) = standard::<T>(grid, exec, extra, Kind::Identity, 0..extra.n, serial());
    let what = format!("standard identity {name} grid={:?}", grid.shape());
    check_solution(
        extra.n,
        0..extra.n,
        &identity,
        None,
        &z,
        &values,
        T::EPS,
        &what,
    );
    check_colmat(extra.n, &identity, None, &values, T::EPS, &what);

    // Generalized random, full spectrum, then reuse its factorized B.
    let gen_a = dense::<T>(Kind::Random, main.n);
    let gen_b = dense::<T>(Kind::PositiveDefinite, main.n);
    let (gen_values, gen_z, b_factor, ld, _) = generalized_full::<T>(
        grid,
        exec,
        main,
        Kind::Random,
        Kind::PositiveDefinite,
        0..main.n,
        serial(),
    );
    assert_same_on_all_ranks(&world, &gen_values, &format!("generalized {name}"));
    let what = format!("generalized {name} n={} grid={:?}", main.n, grid.shape());
    check_solution(
        main.n,
        0..main.n,
        &gen_a,
        Some(&gen_b),
        &gen_z,
        &gen_values,
        T::EPS,
        &what,
    );
    check_colmat(main.n, &gen_a, Some(&gen_b), &gen_values, T::EPS, &what);

    // Reuse of the factorization gives the same results as the full call, and
    // does not modify B.
    let b_for_range = b_factor.clone();
    let before = bits(&b_factor);
    let (reuse_values, reuse_z, b_after) = generalized_factorized::<T>(
        grid,
        exec,
        main,
        Kind::Random,
        b_factor,
        ld,
        0..main.n,
        serial(),
    );
    assert_eq!(bits(&b_after), before, "{what}: factorized call modified B");
    assert_eq!(
        reuse_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        gen_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "{what}: reused factorization eigenvalues differ"
    );
    assert_eq!(
        dense_bits(&reuse_z),
        dense_bits(&gen_z),
        "{what}: reused factorization eigenvectors differ"
    );

    // A = B is a degenerate generalized problem with every eigenvalue one.
    let same = dense::<T>(Kind::PositiveDefinite, extra.n);
    let (values, z, _, _, _) = generalized_full::<T>(
        grid,
        exec,
        extra,
        Kind::PositiveDefinite,
        Kind::PositiveDefinite,
        0..extra.n,
        serial(),
    );
    let what = format!("generalized A=B {name} grid={:?}", grid.shape());
    check_solution(
        extra.n,
        0..extra.n,
        &same,
        Some(&same),
        &z,
        &values,
        T::EPS,
        &what,
    );
    check_colmat(extra.n, &same, Some(&same), &values, T::EPS, &what);

    // Generalized small matrix.
    let small_b = dense::<T>(Kind::PositiveDefinite, small.n);
    let (values, z, _, _, _) = generalized_full::<T>(
        grid,
        exec,
        small,
        Kind::Random,
        Kind::PositiveDefinite,
        0..small.n,
        serial(),
    );
    let what = format!("generalized small {name} grid={:?}", grid.shape());
    check_solution(
        small.n,
        0..small.n,
        &small_a,
        Some(&small_b),
        &z,
        &values,
        T::EPS,
        &what,
    );
    check_colmat(small.n, &small_a, Some(&small_b), &values, T::EPS, &what);

    // A middle, non-tile-aligned column range for the standard solver.
    let range = 2..main.n - 1;
    let (range_values, range_z) =
        standard::<T>(grid, exec, main, Kind::Random, range.clone(), serial());
    assert_eq!(
        range_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        std_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "{what}: standard range eigenvalues differ"
    );
    let what_range = format!("standard range {name} grid={:?}", grid.shape());
    check_solution(
        main.n,
        range.clone(),
        &std_a,
        None,
        &range_z,
        &std_values,
        T::EPS,
        &what_range,
    );
    let mut difference = 0.0;
    for j in range.clone() {
        for i in 0..main.n {
            let at = i + j * main.n;
            difference += (range_z[at] - std_z[at]).norm_sqr();
        }
    }
    let bound = 100.0 * main.n as f64 * T::EPS;
    assert!(
        difference.sqrt() <= bound * norm(&std_a),
        "{what_range}: differs from full call by {} above {}",
        difference.sqrt(),
        bound * norm(&std_a)
    );

    // A middle range through the factorized generalized solver, reusing B.
    let (range_values, range_z, _) = generalized_factorized::<T>(
        grid,
        exec,
        main,
        Kind::Random,
        b_for_range,
        ld,
        range.clone(),
        serial(),
    );
    assert_eq!(
        range_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        gen_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "{what}: generalized range eigenvalues differ"
    );
    let what_range = format!("generalized range {name} grid={:?}", grid.shape());
    check_solution(
        main.n,
        range.clone(),
        &gen_a,
        Some(&gen_b),
        &range_z,
        &gen_values,
        T::EPS,
        &what_range,
    );
    let mut difference = 0.0;
    for j in range.clone() {
        for i in 0..main.n {
            let at = i + j * main.n;
            difference += (range_z[at] - gen_z[at]).norm_sqr();
        }
    }
    let bound = 100.0 * main.n as f64 * T::EPS;
    let input_norm = norm(&gen_a).max(norm(&gen_b));
    assert!(
        difference.sqrt() <= bound * input_norm,
        "{what_range}: differs from full call by {} above {}",
        difference.sqrt(),
        bound * input_norm
    );

    // B is not positive definite: every rank returns the same info.
    let dist = distribution(grid, main);
    let (rows, _) = dist.local_shape();
    let ld = rows.max(1);
    let mut a = local::<T>(dist, Kind::Random, ld, main.n);
    let pivot = main.n / 2;
    let mut b = local::<T>(dist, Kind::Indefinite(pivot), ld, main.n);
    let mut z = nan_local::<T>(dist, ld);
    let result = {
        let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a, ld);
        let mut matrix_b = MatrixMut::from_scalapack(dist, &mut b, ld);
        let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z, ld);
        hermitian_generalized_eigensolver(
            exec,
            serial(),
            grid,
            &mut matrix_a,
            &mut matrix_b,
            &mut matrix_z,
            0..main.n,
        )
    };
    let info = match result {
        Err(GeneralizedEigensolverError::NotPositiveDefinite { info }) => info,
        other => panic!("{name}: expected non-positive-definite error, got {other:?}"),
    };
    assert_eq!(info, pivot + 1, "{name}: failing leading minor");
    let mine = info as u64;
    let mut low = 0_u64;
    let mut high = 0_u64;
    world.all_reduce_into(&mine, &mut low, SystemOperation::min());
    world.all_reduce_into(&mine, &mut high, SystemOperation::max());
    assert_eq!((low, high), (mine, mine), "{name}: ranks disagree on error");

    // Exercise the worker-pool path on a small problem for the wider scalars.
    if parallel {
        let options = Options::default();
        let (values, z) = standard::<T>(grid, exec, main, Kind::Random, 0..main.n, options);
        let what = format!("parallel standard {name} grid={:?}", grid.shape());
        check_solution(main.n, 0..main.n, &std_a, None, &z, &values, T::EPS, &what);
        check_colmat(main.n, &std_a, None, &values, T::EPS, &what);
        let (values, z, _, _, _) = generalized_full::<T>(
            grid,
            exec,
            main,
            Kind::Random,
            Kind::PositiveDefinite,
            0..main.n,
            options,
        );
        let what = format!("parallel generalized {name} grid={:?}", grid.shape());
        check_solution(
            main.n,
            0..main.n,
            &gen_a,
            Some(&gen_b),
            &z,
            &values,
            T::EPS,
            &what,
        );
        check_colmat(main.n, &gen_a, Some(&gen_b), &values, T::EPS, &what);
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
        .threads(3)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let mut exec = Exec::new(&pool, 3).unwrap();
    scalar::<f32>(&grid, &mut exec, false);
    scalar::<f64>(&grid, &mut exec, true);
    scalar::<Complex32>(&grid, &mut exec, false);
    scalar::<Complex64>(&grid, &mut exec, true);
}
