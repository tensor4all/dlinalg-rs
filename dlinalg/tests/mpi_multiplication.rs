//! Distributed matrix products, column scaling and the sphaira use case,
//! launched with 1, 4 or 6 ranks under a timeout.

use colmat::{
    Mat, Par, ParShape,
    diag::DiagMut,
    dyn_stack::{MemBuffer, MemStack},
    linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch},
};
use dlinalg::{
    Axis, Distribution, MatrixMut, ProductScalar, gemm, gemm_adjoint_left, gemm_hermitian,
    mpi::Grid, scale_columns,
};
use dlinalg_flow::{Options, Stats};
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: ProductScalar + Default + std::fmt::Debug {
    const EPS: f64;
    const COMPLEX: bool;
    /// The imaginary part is dropped by real types.
    fn new(re: f64, im: f64) -> Self;
    fn wide(self) -> Complex64;
    fn float(value: f64) -> Self::Real;
    fn wide_real(value: Self::Real) -> f64;
}

macro_rules! real {
    ($t:ty) => {
        impl Element for $t {
            const EPS: f64 = <$t>::EPSILON as f64;
            const COMPLEX: bool = false;
            fn new(re: f64, _: f64) -> Self {
                re as $t
            }
            fn wide(self) -> Complex64 {
                Complex64::new(self as f64, 0.0)
            }
            fn float(value: f64) -> Self::Real {
                value as $t
            }
            fn wide_real(value: Self::Real) -> f64 {
                value as f64
            }
        }
    };
}
macro_rules! complex {
    ($t:ty, $r:ty) => {
        impl Element for $t {
            const EPS: f64 = <$r>::EPSILON as f64;
            const COMPLEX: bool = true;
            fn new(re: f64, im: f64) -> Self {
                <$t>::new(re as $r, im as $r)
            }
            fn wide(self) -> Complex64 {
                Complex64::new(self.re as f64, self.im as f64)
            }
            fn float(value: f64) -> Self::Real {
                value as $r
            }
            fn wide_real(value: Self::Real) -> f64 {
                value as f64
            }
        }
    };
}
real!(f32);
real!(f64);
complex!(Complex32, f32);
complex!(Complex64, f64);

/// A seeded value in `[-0.5, 0.5)`.
fn random(i: usize, j: usize, salt: u64) -> f64 {
    let mut x = (i as u64) << 32 ^ j as u64 ^ salt << 48 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

const NAN: (f64, f64) = (f64::NAN, f64::NAN);
const SENTINEL: (f64, f64) = (12345.0, -54321.0);

fn general_entry(i: usize, j: usize, salt: u64) -> (f64, f64) {
    (random(i, j, salt), random(i, j, salt + 1))
}

/// The lower triangle of a Hermitian matrix, with a real diagonal.
fn hermitian_lower(i: usize, j: usize) -> (f64, f64) {
    if i == j {
        (random(i, j, 7), 0.0)
    } else if i > j {
        (random(i, j, 7), random(i, j, 8))
    } else {
        let (re, im) = hermitian_lower(j, i);
        (re, -im)
    }
}

fn hermitian_local(i: usize, j: usize) -> (f64, f64) {
    if i < j { NAN } else { hermitian_lower(i, j) }
}

/// A dense column-major matrix, for reference results and local solvers.
#[derive(Clone)]
struct Dense {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

impl Dense {
    fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> Complex64) -> Self {
        let data = (0..rows * cols).map(|k| f(k % rows, k / rows)).collect();
        Self { rows, cols, data }
    }

    fn at(&self, i: usize, j: usize) -> Complex64 {
        self.data[i + j * self.rows]
    }

    fn adjoint(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |i, j| self.at(j, i).conj())
    }

    fn mul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        Self::from_fn(self.rows, other.cols, |i, j| {
            (0..self.cols).map(|k| self.at(i, k) * other.at(k, j)).sum()
        })
    }

    fn scale(&self, alpha: Complex64) -> Self {
        Self::from_fn(self.rows, self.cols, |i, j| self.at(i, j) * alpha)
    }

    fn add(&self, other: &Self) -> Self {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        Self::from_fn(self.rows, self.cols, |i, j| self.at(i, j) + other.at(i, j))
    }

    fn norm(&self) -> f64 {
        self.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
    }

    fn check(&self, reference: &Self, order: usize, eps: f64, what: &str) {
        let difference = Self::from_fn(self.rows, self.cols, |i, j| {
            self.at(i, j) - reference.at(i, j)
        });
        let bound = 100.0 * order as f64 * eps;
        let scale = reference.norm();
        if scale == 0.0 {
            assert_eq!(
                difference.norm(),
                0.0,
                "{what}: nonzero difference from zero"
            );
        } else {
            assert!(
                difference.norm() <= bound * scale,
                "{what}: {} above {bound}",
                difference.norm() / scale
            );
        }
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

fn distribution(grid: &Grid<'_>, rows_len: usize, cols_len: usize, layout: Layout) -> Distribution {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let axis = |len, ranks: i32, rank: i32, source| {
        Axis::new(
            len,
            layout.block,
            layout.tile,
            ranks as usize,
            rank as usize,
            source,
            layout.offset,
        )
    };
    Distribution {
        rows: axis(rows_len, nr, r, layout.source.0),
        cols: axis(cols_len, nc, c, layout.source.1),
    }
}

fn each(dist: Distribution, mut f: impl FnMut(usize, usize, usize)) {
    let (rows, cols) = dist.local_shape();
    for j in 0..cols {
        for i in 0..rows {
            let row = dist.rows.global_element(i).unwrap();
            let col = dist.cols.global_element(j).unwrap();
            f(i + j * rows, row, col);
        }
    }
}

fn local<T: Element>(dist: Distribution, entry: impl Fn(usize, usize) -> (f64, f64)) -> Vec<T> {
    let (rows, cols) = dist.local_shape();
    let mut data = vec![T::default(); rows * cols];
    each(dist, |k, i, j| {
        let (re, im) = entry(i, j);
        data[k] = T::new(re, im);
    });
    data
}

fn local_dense<T: Element>(dist: Distribution, dense: &Mat<T>) -> Vec<T> {
    let (rows, cols) = dist.local_shape();
    let mut data = vec![T::default(); rows * cols];
    each(dist, |k, i, j| data[k] = dense[(i, j)]);
    data
}

fn dense<T: Element>(
    rows: usize,
    cols: usize,
    entry: impl Fn(usize, usize) -> (f64, f64),
) -> Dense {
    Dense::from_fn(rows, cols, |i, j| {
        let (re, im) = entry(i, j);
        T::new(re, im).wide()
    })
}

fn gather<T: Element>(
    dist: Distribution,
    data: &[T],
    keep: impl Fn(usize, usize) -> bool,
) -> Dense {
    let (m, n) = (dist.rows.len(), dist.cols.len());
    let mut send = vec![Complex64::default(); m * n];
    each(dist, |k, i, j| {
        if keep(i, j) {
            send[i + j * m] = data[k].wide();
        }
    });
    let mut all = vec![Complex64::default(); m * n];
    SimpleCommunicator::world().all_reduce_into(&send[..], &mut all[..], SystemOperation::sum());
    Dense {
        rows: m,
        cols: n,
        data: all,
    }
}

fn bits<T: Element>(x: T) -> (u64, u64) {
    let x = x.wide();
    (x.re.to_bits(), x.im.to_bits())
}

fn all_bits<T: Element>(data: &[T]) -> Vec<(u64, u64)> {
    data.iter().map(|&x| bits(x)).collect()
}

/// Serial, parallel and mixed execution.
fn modes() -> [Options; 3] {
    let serial = Options {
        serial: true,
        ..Options::default()
    };
    let parallel = Options::default();
    let mixed = Options {
        serial: SimpleCommunicator::world().rank() % 2 == 0,
        ..Options::default()
    };
    [serial, parallel, mixed]
}

fn alpha_value<T: Element>() -> T {
    T::new(1.25, -0.5)
}

fn beta_value<T: Element>(beta: (f64, f64)) -> T {
    T::new(beta.0, beta.1)
}

fn assert_stats(stats: Stats, options: Options, what: &str) {
    assert!(!stats.team_refused, "{what}: team refused");
    let expected = if options.serial { 1 } else { 3 };
    assert_eq!(stats.participants, expected, "{what}: participants");
}

#[allow(clippy::too_many_arguments)]
fn check_gemm<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    m: usize,
    k: usize,
    n: usize,
    layout: Layout,
    beta: (f64, f64),
    nan_c: bool,
) {
    let alpha = alpha_value::<T>();
    let beta_t = beta_value::<T>(beta);
    let (alpha_w, beta_w) = (alpha.wide(), beta_t.wide());
    let a_entry = |i, j| general_entry(i, j, 1);
    let b_entry = |i, j| general_entry(i, j, 3);
    let c_entry = |i, j| general_entry(i, j, 5);
    let da = distribution(grid, m, k, layout);
    let db = distribution(grid, k, n, layout);
    let dc = distribution(grid, m, n, layout);
    let a: Vec<T> = local(da, a_entry);
    let b: Vec<T> = local(db, b_entry);
    let c: Vec<T> = local(dc, if nan_c { |_, _| NAN } else { c_entry });
    let dense_a = dense::<T>(m, k, a_entry);
    let dense_b = dense::<T>(k, n, b_entry);
    let dense_c = dense::<T>(m, n, c_entry);
    let mut reference = dense_a.mul(&dense_b).scale(alpha_w);
    if beta_w != Complex64::new(0.0, 0.0) {
        reference = reference.add(&dense_c.scale(beta_w));
    }

    let (ld_a, ld_b, ld_c) = (
        da.local_shape().0.max(1),
        db.local_shape().0.max(1),
        dc.local_shape().0.max(1),
    );
    let mut first = None;
    for options in modes() {
        let (mut a_used, mut b_used, mut c_used) = (a.clone(), b.clone(), c.clone());
        let mut ma = MatrixMut::from_scalapack(da, &mut a_used, ld_a);
        let mut mb = MatrixMut::from_scalapack(db, &mut b_used, ld_b);
        let mut mc = MatrixMut::from_scalapack(dc, &mut c_used, ld_c);
        let stats = gemm(
            exec, options, grid, alpha, &mut ma, &mut mb, beta_t, &mut mc,
        );
        assert_stats(stats, options, "gemm");
        assert_eq!(all_bits(&a), all_bits(&a_used), "A modified");
        assert_eq!(all_bits(&b), all_bits(&b_used), "B modified");
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&c_used), "not bitwise equal");
            continue;
        }
        first = Some(all_bits(&c_used));
        if m == 0 || n == 0 {
            continue;
        }
        let result = gather(dc, &c_used, |_, _| true);
        result.check(&reference, m.max(k).max(n), T::EPS, "gemm");
    }
}

fn check_hermitian<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    m: usize,
    n: usize,
    layout: Layout,
    beta: (f64, f64),
    nan_c: bool,
) {
    let alpha = alpha_value::<T>();
    let beta_t = beta_value::<T>(beta);
    let (alpha_w, beta_w) = (alpha.wide(), beta_t.wide());
    let b_entry = |i, j| general_entry(i, j, 3);
    let c_entry = |i, j| general_entry(i, j, 5);
    let da = distribution(grid, m, m, layout);
    let db = distribution(grid, m, n, layout);
    let dc = distribution(grid, m, n, layout);
    let a: Vec<T> = local(da, hermitian_local);
    let b: Vec<T> = local(db, b_entry);
    let c: Vec<T> = local(dc, if nan_c { |_, _| NAN } else { c_entry });
    let dense_a = dense::<T>(m, m, hermitian_lower);
    let dense_b = dense::<T>(m, n, b_entry);
    let dense_c = dense::<T>(m, n, c_entry);
    let mut reference = dense_a.mul(&dense_b).scale(alpha_w);
    if beta_w != Complex64::new(0.0, 0.0) {
        reference = reference.add(&dense_c.scale(beta_w));
    }

    let (ld_a, ld_b, ld_c) = (
        da.local_shape().0.max(1),
        db.local_shape().0.max(1),
        dc.local_shape().0.max(1),
    );
    let mut first = None;
    for options in modes() {
        let (mut a_used, mut b_used, mut c_used) = (a.clone(), b.clone(), c.clone());
        let mut ma = MatrixMut::from_scalapack(da, &mut a_used, ld_a);
        let mut mb = MatrixMut::from_scalapack(db, &mut b_used, ld_b);
        let mut mc = MatrixMut::from_scalapack(dc, &mut c_used, ld_c);
        let stats = gemm_hermitian(
            exec, options, grid, alpha, &mut ma, &mut mb, beta_t, &mut mc,
        );
        assert_stats(stats, options, "hermitian");
        assert_eq!(all_bits(&a), all_bits(&a_used), "A modified");
        assert_eq!(all_bits(&b), all_bits(&b_used), "B modified");
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&c_used), "not bitwise equal");
            continue;
        }
        first = Some(all_bits(&c_used));
        if m == 0 || n == 0 {
            continue;
        }
        let result = gather(dc, &c_used, |_, _| true);
        result.check(&reference, m.max(n), T::EPS, "hermitian");
    }
}

#[allow(clippy::too_many_arguments)]
fn check_adjoint<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    k: usize,
    m: usize,
    n: usize,
    a_layout: Layout,
    b_layout: Layout,
    c_layout: Layout,
    beta: (f64, f64),
    nan_c: bool,
    lower: bool,
) {
    let alpha = alpha_value::<T>();
    let beta_t = beta_value::<T>(beta);
    let (alpha_w, beta_w) = (alpha.wide(), beta_t.wide());
    let a_entry = |i, j| general_entry(i, j, 1);
    let b_entry = |i, j| general_entry(i, j, 3);
    let c_entry = |i, j| general_entry(i, j, 5);
    let da = distribution(grid, k, m, a_layout);
    let db = distribution(grid, k, n, b_layout);
    let dc = distribution(grid, m, n, c_layout);
    let a: Vec<T> = local(da, a_entry);
    let b: Vec<T> = local(db, b_entry);
    let c: Vec<T> = local(dc, |i, j| {
        if lower && i < j {
            SENTINEL
        } else if nan_c {
            NAN
        } else {
            c_entry(i, j)
        }
    });
    let dense_a = dense::<T>(k, m, a_entry);
    let dense_b = dense::<T>(k, n, b_entry);
    let dense_c = dense::<T>(m, n, c_entry);
    let mut reference = dense_a.adjoint().mul(&dense_b).scale(alpha_w);
    if beta_w != Complex64::new(0.0, 0.0) {
        reference = reference.add(&dense_c.scale(beta_w));
    }

    let (ld_a, ld_b, ld_c) = (
        da.local_shape().0.max(1),
        db.local_shape().0.max(1),
        dc.local_shape().0.max(1),
    );
    let mut first = None;
    for options in modes() {
        let (mut a_used, mut b_used, mut c_used) = (a.clone(), b.clone(), c.clone());
        let mut ma = MatrixMut::from_scalapack(da, &mut a_used, ld_a);
        let mut mb = MatrixMut::from_scalapack(db, &mut b_used, ld_b);
        let mut mc = MatrixMut::from_scalapack(dc, &mut c_used, ld_c);
        let stats = gemm_adjoint_left(
            exec, options, grid, alpha, &mut ma, &mut mb, beta_t, &mut mc, lower,
        );
        assert_stats(stats, options, "adjoint");
        assert_eq!(all_bits(&a), all_bits(&a_used), "A modified");
        assert_eq!(all_bits(&b), all_bits(&b_used), "B modified");
        if lower {
            each(dc, |idx, i, j| {
                if i < j {
                    assert_eq!(bits(c_used[idx]), bits(c[idx]), "upper triangle written");
                }
            });
        }
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&c_used), "not bitwise equal");
            continue;
        }
        first = Some(all_bits(&c_used));
        if m == 0 || n == 0 {
            continue;
        }
        let keep = |i: usize, j: usize| !lower || i >= j;
        let result = gather(dc, &c_used, keep);
        if lower {
            let reference = Dense::from_fn(m, n, |i, j| {
                if i >= j {
                    reference.at(i, j)
                } else {
                    Complex64::default()
                }
            });
            result.check(&reference, m.max(k).max(n), T::EPS, "adjoint lower");
        } else {
            result.check(&reference, m.max(k).max(n), T::EPS, "adjoint");
        }
    }
}

fn check_scale<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    m: usize,
    n: usize,
    layout: Layout,
) {
    let entry = |i, j| general_entry(i, j, 1);
    let dist = distribution(grid, m, n, layout);
    let data: Vec<T> = local(dist, entry);
    let raw_factors: Vec<f64> = (0..n).map(|j| 0.5 + random(j, 0, 11)).collect();
    let factors: Vec<T::Real> = raw_factors.iter().map(|&x| T::float(x)).collect();
    let wide_factors: Vec<f64> = factors.iter().map(|&x| T::wide_real(x)).collect();
    let reference = Dense::from_fn(m, n, |i, j| {
        let (re, im) = entry(i, j);
        T::new(re, im).wide() * wide_factors[j]
    });
    let ld = dist.local_shape().0.max(1);
    let mut first = None;
    for options in modes() {
        let mut used = data.clone();
        let mut matrix = MatrixMut::from_scalapack(dist, &mut used, ld);
        let stats = scale_columns(exec, options, grid, &mut matrix, &factors);
        assert_stats(stats, options, "scale columns");
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&used), "not bitwise equal");
            continue;
        }
        first = Some(all_bits(&used));
        if m == 0 || n == 0 {
            continue;
        }
        let result = gather(dist, &used, |_, _| true);
        result.check(&reference, m.max(n), T::EPS, "scale columns");
    }
}

fn local_eigh<T: Element>(a: &Mat<T>) -> (Vec<T::Real>, Mat<T>) {
    let n = a.nrows();
    let mut values = vec![T::new(0.0, 0.0); n];
    let mut vectors = Mat::<T>::from_fn(n, n, |_, _| T::new(0.0, 0.0));
    let params = Default::default();
    let mut memory = MemBuffer::new(self_adjoint_evd_scratch::<T>(
        n,
        ComputeEigenvectors::Yes,
        ParShape::Seq,
        params,
    ));
    self_adjoint_evd(
        a.as_ref(),
        DiagMut::from_slice_mut(&mut values),
        Some(vectors.as_mut()),
        Par::Seq,
        MemStack::new(&mut memory),
        params,
    )
    .expect("local eigensolver");
    let real_values = values.iter().map(|v| T::float(v.wide().re)).collect();
    (real_values, vectors)
}

fn sphaira<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    n: usize,
    m: usize,
    k: usize,
    layout: Layout,
) {
    // A nearly singular Hermitian positive definite overlap matrix S = Q Lambda Q^H.
    // The m retained eigenvalues are well separated by a gap from the tiny
    // discarded ones, keeping X = U Lambda^(-1/2) well conditioned.
    let mut q = vec![Complex64::default(); n * n];
    for j in 0..n {
        let mut v: Vec<Complex64> = (0..n)
            .map(|i| {
                Complex64::new(
                    random(i, j, 21),
                    if T::COMPLEX { random(i, j, 22) } else { 0.0 },
                )
            })
            .collect();
        for l in 0..j {
            let dot: Complex64 = (0..n).map(|i| q[i + l * n].conj() * v[i]).sum();
            for i in 0..n {
                v[i] -= dot * q[i + l * n];
            }
        }
        let norm = v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        for i in 0..n {
            q[i + j * n] = v[i] / norm;
        }
    }
    let eigenvalues: Vec<f64> = (0..n)
        .map(|j| {
            if j < m {
                10_f64.powf(-1.5 * j as f64 / (m - 1).max(1) as f64)
            } else {
                10_f64.powf(-6.0 - 6.0 * (j - m) as f64 / (n - m - 1).max(1) as f64)
            }
        })
        .collect();
    let mut s_dense = vec![Complex64::default(); n * n];
    for j in 0..n {
        for i in 0..n {
            let mut value = Complex64::default();
            for l in 0..n {
                value += q[i + l * n] * eigenvalues[l] * q[j + l * n].conj();
            }
            s_dense[i + j * n] = value;
        }
    }
    let s_entry = |i: usize, j: usize| (s_dense[i + j * n].re, s_dense[i + j * n].im);
    let s_local_entry = |i: usize, j: usize| if i < j { NAN } else { s_entry(i, j) };
    let dist_s = distribution(grid, n, n, layout);
    let s_local: Vec<T> = local(dist_s, s_local_entry);
    let s_t = Mat::<T>::from_fn(n, n, |i, j| {
        let (re, im) = s_entry(i, j);
        T::new(re, im)
    });
    let (values, u_full) = local_eigh(&s_t);
    let kept = n - m;
    let mut factors = Vec::with_capacity(m);
    for &value in values.iter().skip(kept) {
        let value = T::wide_real(value);
        factors.push(T::float(1.0 / value.sqrt()));
    }
    let u_dense = |i: usize, j: usize| u_full[(i, kept + j)];
    let options = Options::default();

    // Step 1: X = U Lambda^(-1/2).
    let dist_u = distribution(grid, n, m, layout);
    let u_kept = Mat::<T>::from_fn(n, m, u_dense);
    let mut u_local = local_dense(dist_u, &u_kept);
    let ld_u = dist_u.local_shape().0.max(1);
    {
        let mut view = MatrixMut::from_scalapack(dist_u, &mut u_local, ld_u);
        let stats = scale_columns(exec, options, grid, &mut view, &factors);
        assert_stats(stats, options, "sphaira scale");
    }
    let x_local = u_local;

    // H is a Hermitian matrix, stored lower in distributed form.
    let h_entry = hermitian_lower;
    let h_local_entry = hermitian_local;
    let dist_h = distribution(grid, n, n, layout);
    let h_local: Vec<T> = local(dist_h, h_local_entry);
    let dense_h = dense::<T>(n, n, h_entry);

    // Step 2: H' = X^H (H X), lower triangle only.
    let dist_t = distribution(grid, n, m, layout);
    let t_local: Vec<T> =
        vec![T::new(f64::NAN, f64::NAN); dist_t.local_shape().0 * dist_t.local_shape().1];
    let mut h_used = h_local.clone();
    let mut x_used = x_local.clone();
    let mut t_used = t_local.clone();
    let ld_h = dist_h.local_shape().0.max(1);
    let ld_t = dist_t.local_shape().0.max(1);
    {
        let mut mh = MatrixMut::from_scalapack(dist_h, &mut h_used, ld_h);
        let mut mx = MatrixMut::from_scalapack(dist_u, &mut x_used, ld_u);
        let mut mt = MatrixMut::from_scalapack(dist_t, &mut t_used, ld_t);
        let stats = gemm_hermitian(
            exec,
            options,
            grid,
            T::new(1.0, 0.0),
            &mut mh,
            &mut mx,
            T::new(0.0, 0.0),
            &mut mt,
        );
        assert_stats(stats, options, "sphaira H X");
    }
    let dist_hp = distribution(grid, m, m, layout);
    let hp_local: Vec<T> =
        vec![T::new(f64::NAN, f64::NAN); dist_hp.local_shape().0 * dist_hp.local_shape().1];
    let mut hp_used = hp_local;
    {
        let mut mx = MatrixMut::from_scalapack(dist_u, &mut x_used, ld_u);
        let mut mt = MatrixMut::from_scalapack(dist_t, &mut t_used, ld_t);
        let mut mhp =
            MatrixMut::from_scalapack(dist_hp, &mut hp_used, dist_hp.local_shape().0.max(1));
        let stats = gemm_adjoint_left(
            exec,
            options,
            grid,
            T::new(1.0, 0.0),
            &mut mx,
            &mut mt,
            T::new(0.0, 0.0),
            &mut mhp,
            true,
        );
        assert_stats(stats, options, "sphaira X^H H X");
    }

    // Step 3: H' D = D E for the lowest k states, with the local eigensolver.
    let hp_gathered = gather(dist_hp, &hp_used, |i, j| i >= j);
    let hp_full = Dense::from_fn(m, m, |i, j| {
        if i >= j {
            hp_gathered.at(i, j)
        } else {
            hp_gathered.at(j, i).conj()
        }
    });
    let hp_t = Mat::<T>::from_fn(m, m, |i, j| {
        let v = hp_full.at(i, j);
        T::new(v.re, v.im)
    });
    let (hp_values, hp_vectors) = local_eigh(&hp_t);
    let d_full = Mat::<T>::from_fn(m, k, |i, j| hp_vectors[(i, j)]);

    // Step 4: C = X D.
    let dense_x = Dense::from_fn(n, m, |i, j| {
        let v = u_dense(i, j).wide();
        let f = T::wide_real(factors[j]);
        v * f
    });
    let dist_d = distribution(grid, m, k, layout);
    let d_local = local_dense(dist_d, &d_full);
    let dist_c = distribution(grid, n, k, layout);
    let c_local: Vec<T> =
        vec![T::new(f64::NAN, f64::NAN); dist_c.local_shape().0 * dist_c.local_shape().1];
    let mut c_used = c_local.clone();
    {
        let mut d_used = d_local.clone();
        let mut mx = MatrixMut::from_scalapack(dist_u, &mut x_used, ld_u);
        let mut md = MatrixMut::from_scalapack(dist_d, &mut d_used, dist_d.local_shape().0.max(1));
        let mut mc = MatrixMut::from_scalapack(dist_c, &mut c_used, dist_c.local_shape().0.max(1));
        let stats = gemm(
            exec,
            options,
            grid,
            T::new(1.0, 0.0),
            &mut mx,
            &mut md,
            T::new(0.0, 0.0),
            &mut mc,
        );
        assert_stats(stats, options, "sphaira X D");
    }
    let dense_d = Dense::from_fn(m, k, |i, j| d_full[(i, j)].wide());
    let c = gather(dist_c, &c_used, |_, _| true);
    c.check(
        &dense_x.mul(&dense_d),
        n.max(m).max(k),
        T::EPS,
        "sphaira X D",
    );

    // Check X^H S X = I.
    let dist_sx = distribution(grid, n, m, layout);
    let sx_local: Vec<T> =
        vec![T::new(f64::NAN, f64::NAN); dist_sx.local_shape().0 * dist_sx.local_shape().1];
    let mut sx_used = sx_local;
    {
        let mut s_used = s_local.clone();
        let ld_s = dist_s.local_shape().0.max(1);
        let mut ms = MatrixMut::from_scalapack(dist_s, &mut s_used, ld_s);
        let mut mx = MatrixMut::from_scalapack(dist_u, &mut x_used, ld_u);
        let mut msx =
            MatrixMut::from_scalapack(dist_sx, &mut sx_used, dist_sx.local_shape().0.max(1));
        let stats = gemm_hermitian(
            exec,
            options,
            grid,
            T::new(1.0, 0.0),
            &mut ms,
            &mut mx,
            T::new(0.0, 0.0),
            &mut msx,
        );
        assert_stats(stats, options, "sphaira S X");
    }
    let mut g_local: Vec<T> =
        vec![T::new(f64::NAN, f64::NAN); dist_hp.local_shape().0 * dist_hp.local_shape().1];
    {
        let mut mx = MatrixMut::from_scalapack(dist_u, &mut x_used, ld_u);
        let mut msx =
            MatrixMut::from_scalapack(dist_sx, &mut sx_used, dist_sx.local_shape().0.max(1));
        let mut mg =
            MatrixMut::from_scalapack(dist_hp, &mut g_local, dist_hp.local_shape().0.max(1));
        let stats = gemm_adjoint_left(
            exec,
            options,
            grid,
            T::new(1.0, 0.0),
            &mut mx,
            &mut msx,
            T::new(0.0, 0.0),
            &mut mg,
            false,
        );
        assert_stats(stats, options, "sphaira X^H S X");
    }
    let g = gather(dist_hp, &g_local, |_, _| true);
    let identity = Dense::from_fn(m, m, |i, j| if i == j { 1.0.into() } else { 0.0.into() });
    g.check(&identity, n, T::EPS, "X^H S X = I");

    // Eigenvalues against a dense calculation of X^H (H X).
    let dense_hp = dense_x.adjoint().mul(&dense_h).mul(&dense_x);
    let dense_hp_t = Mat::<T>::from_fn(m, m, |i, j| {
        let v = dense_hp.at(i, j);
        T::new(v.re, v.im)
    });
    let (reference_values, _) = local_eigh(&dense_hp_t);
    let bound = 100.0 * n as f64 * T::EPS * dense_hp.norm().max(1.0);
    for i in 0..k {
        let got = T::wide_real(hp_values[i]);
        let want = T::wide_real(reference_values[i]);
        assert!(
            (got - want).abs() <= bound,
            "eigenvalue {i}: {got} vs {want}, bound {bound}"
        );
    }
}

fn check_gemm_submatrix<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    layout: Layout,
    beta: (f64, f64),
    nan_c: bool,
) {
    // Submatrices of larger parent matrices, with nonzero offsets.
    let (pa_m, pa_k, pb_k, pb_n, pc_m, pc_n) = (11, 10, 10, 9, 11, 9);
    let (a_rows, a_cols) = (1..8, 2..7);
    let (b_rows, b_cols) = (2..7, 1..5);
    let (c_rows, c_cols) = (1..8, 1..5);
    let (m, k, n) = (7, 5, 4);
    let a_entry = |i, j| general_entry(i, j, 1);
    let b_entry = |i, j| general_entry(i, j, 3);
    let c_entry = |i, j| general_entry(i, j, 5);
    let dpa = distribution(grid, pa_m, pa_k, layout);
    let dpb = distribution(grid, pb_k, pb_n, layout);
    let dpc = distribution(grid, pc_m, pc_n, layout);
    let a: Vec<T> = local(dpa, a_entry);
    let b: Vec<T> = local(dpb, b_entry);
    let c: Vec<T> = local(dpc, if nan_c { |_, _| NAN } else { c_entry });
    let alpha = alpha_value::<T>();
    let beta_t = beta_value::<T>(beta);
    let (alpha_w, beta_w) = (alpha.wide(), beta_t.wide());
    let mut reference = dense::<T>(m, k, |i, j| a_entry(a_rows.start + i, a_cols.start + j))
        .mul(&dense::<T>(k, n, |i, j| {
            b_entry(b_rows.start + i, b_cols.start + j)
        }))
        .scale(alpha_w);
    if beta_w != Complex64::new(0.0, 0.0) {
        reference = reference.add(
            &dense::<T>(m, n, |i, j| c_entry(c_rows.start + i, c_cols.start + j)).scale(beta_w),
        );
    }
    let (ld_a, ld_b, ld_c) = (
        dpa.local_shape().0.max(1),
        dpb.local_shape().0.max(1),
        dpc.local_shape().0.max(1),
    );
    let dc = dpc.submatrix(c_rows.clone(), c_cols.clone());
    let mut first = None;
    for options in modes() {
        let (mut a_used, mut b_used, mut c_used) = (a.clone(), b.clone(), c.clone());
        {
            let mut ma = MatrixMut::from_scalapack(dpa, &mut a_used, ld_a);
            let mut mb = MatrixMut::from_scalapack(dpb, &mut b_used, ld_b);
            let mut mc = MatrixMut::from_scalapack(dpc, &mut c_used, ld_c);
            let mut sa = ma.submatrix_mut(a_rows.clone(), a_cols.clone());
            let mut sb = mb.submatrix_mut(b_rows.clone(), b_cols.clone());
            let mut sc = mc.submatrix_mut(c_rows.clone(), c_cols.clone());
            let stats = gemm(
                exec, options, grid, alpha, &mut sa, &mut sb, beta_t, &mut sc,
            );
            assert_stats(stats, options, "gemm submatrix");
        }
        assert_eq!(all_bits(&a), all_bits(&a_used), "A modified");
        assert_eq!(all_bits(&b), all_bits(&b_used), "B modified");
        each(dpc, |idx, i, j| {
            if !(c_rows.contains(&i) && c_cols.contains(&j)) {
                assert_eq!(
                    bits(c_used[idx]),
                    bits(c[idx]),
                    "outside submatrix modified"
                );
            }
        });
        let subdata = {
            let mut mc = MatrixMut::from_scalapack(dpc, &mut c_used, ld_c);
            let sc = mc.submatrix_mut(c_rows.clone(), c_cols.clone());
            let local = sc.local();
            let (rows, cols) = dc.local_shape();
            let mut data = vec![T::default(); rows * cols];
            for j in 0..cols {
                for i in 0..rows {
                    data[i + j * rows] = local[(i, j)];
                }
            }
            data
        };
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&subdata), "not bitwise equal");
            continue;
        }
        first = Some(all_bits(&subdata));
        let result = gather(dc, &subdata, |_, _| true);
        result.check(&reference, m.max(k).max(n), T::EPS, "gemm submatrix");
    }
}

fn cases<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>) {
    let (nr, nc) = grid.shape();
    let last = (nr as usize - 1, nc as usize - 1);
    let layout = |tile, block, offset, source| Layout {
        tile,
        block,
        offset,
        source,
    };
    let three = layout(3, 3, 0, last);
    let small = layout(2, 2, 0, last);
    let beta0 = ((0.0, 0.0), true);
    let beta1 = ((1.0, 0.0), false);

    // General products.
    for (m, k, n, l, beta, nan_c) in [
        (7, 5, 4, three, beta0.0, beta0.1),
        (7, 5, 4, three, beta1.0, beta1.1),
        (7, 5, 4, three, (0.75, 0.25), false),
        // Steps 0 and 2 reuse the same workspace slot.
        (4, 10, 4, three, beta0.0, beta0.1),
        (4, 10, 4, three, beta1.0, beta1.1),
        (1, 1, 1, small, beta1.0, beta1.1),
        (5, 3, 0, three, beta0.0, beta0.1),
        (5, 0, 3, three, beta0.0, beta0.1),
        (5, 0, 3, three, beta1.0, beta1.1),
        (0, 3, 0, three, beta0.0, beta0.1),
    ] {
        check_gemm::<T>(grid, exec, m, k, n, l, beta, nan_c);
    }

    check_gemm_submatrix::<T>(grid, exec, three, beta0.0, beta0.1);
    // beta = 1 on a submatrix whose tiles do not start at (0, 0).
    check_gemm_submatrix::<T>(grid, exec, layout(3, 3, 1, last), beta1.0, beta1.1);

    // Hermitian products, A given by its lower triangle only.
    for (m, n, l, beta, nan_c) in [
        (7, 5, three, beta0.0, beta0.1),
        (7, 5, three, beta1.0, beta1.1),
        (7, 5, three, (0.75, 0.25), false),
        (1, 1, small, beta1.0, beta1.1),
        (5, 0, three, beta0.0, beta0.1),
        (0, 5, three, beta0.0, beta0.1),
    ] {
        check_hermitian::<T>(grid, exec, m, n, l, beta, nan_c);
    }

    // A^H B products, full and lower-triangle results.
    for (k, m, n, l, beta, nan_c) in [
        (5, 7, 4, three, beta0.0, beta0.1),
        (5, 7, 4, three, beta1.0, beta1.1),
        (5, 7, 4, three, (0.75, 0.25), false),
        // Output row blocks of width 3 repeat the workspace slot at steps 0 and 2.
        (5, 10, 4, three, beta0.0, beta0.1),
        (5, 10, 4, three, beta1.0, beta1.1),
        (1, 1, 1, small, beta1.0, beta1.1),
        (3, 5, 0, three, beta0.0, beta0.1),
        (0, 5, 3, three, beta0.0, beta0.1),
        (0, 5, 3, three, beta1.0, beta1.1),
    ] {
        check_adjoint::<T>(grid, exec, k, m, n, l, l, l, beta, nan_c, false);
    }
    // Source ranks differing between A columns and C rows.
    let a_layout = layout(3, 3, 0, (nr as usize - 1, 0));
    check_adjoint::<T>(
        grid, exec, 5, 7, 4, a_layout, three, three, beta1.0, false, false,
    );
    for (m, l, beta, nan_c) in [
        (7, three, beta0.0, beta0.1),
        (7, three, beta1.0, beta1.1),
        (7, three, (0.75, 0.25), false),
        // Steps 0 and 2 reuse the same workspace slot.
        (10, three, beta0.0, beta0.1),
        (10, three, beta1.0, beta1.1),
        (1, small, beta1.0, beta1.1),
        (5, three, beta0.0, beta0.1),
    ] {
        let k = if m == 5 { 0 } else { 5 };
        check_adjoint::<T>(grid, exec, k, m, m, l, l, l, beta, nan_c, true);
    }

    // Scaling of matrix columns.
    for (m, n, l) in [(7, 5, three), (1, 1, small), (5, 0, three)] {
        check_scale::<T>(grid, exec, m, n, l);
    }

    // The four steps of the sphaira use case.
    sphaira::<T>(grid, exec, 13, 5, 3, three);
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
    // Three participants give parallel mode two compute workers, so steps in
    // flight overlap, and the stats checks reject a silent serial fallback.
    let pool = Pool::builder()
        .threads(3)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let mut exec = Exec::new(&pool, 3).unwrap();
    cases::<f32>(&grid, &mut exec);
    cases::<f64>(&grid, &mut exec);
    cases::<Complex32>(&grid, &mut exec);
    cases::<Complex64>(&grid, &mut exec);
}
