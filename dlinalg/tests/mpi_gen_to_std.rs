//! Distributed `L^H` solve and reduction to standard form, launched with 1, 4
//! or 6 ranks under a timeout.

use std::ops::Range;

use colmat::traits::ComplexField;
use dlinalg::{
    Axis, Distribution, MatrixMut, gen_to_std,
    mpi::{Grid, Scalar},
    solve_lower_adjoint,
};
use dlinalg_flow::Options;
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

trait Element: Scalar + ComplexField + Send + Sync + Default {
    const EPS: f64;
    /// The imaginary part is dropped by real types.
    fn new(value: Complex64) -> Self;
    fn wide(self) -> Complex64;
}

macro_rules! real {
    ($t:ty) => {
        impl Element for $t {
            const EPS: f64 = <$t>::EPSILON as f64;
            fn new(value: Complex64) -> Self {
                value.re as $t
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
            fn new(value: Complex64) -> Self {
                <$t>::new(value.re as $r, value.im as $r)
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

/// A seeded value in `[-0.5, 0.5)`.
fn random(i: usize, j: usize, salt: u64) -> f64 {
    let mut x = (i as u64) << 32 ^ j as u64 ^ salt << 48 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

const NAN: Complex64 = Complex64::new(f64::NAN, f64::NAN);

/// A Cholesky factor: NaN above the diagonal, so that reading there shows.
fn factor(i: usize, j: usize) -> Complex64 {
    match i.cmp(&j) {
        std::cmp::Ordering::Less => NAN,
        std::cmp::Ordering::Equal => Complex64::new(3.0 + random(i, j, 1), 0.0),
        std::cmp::Ordering::Greater => Complex64::new(random(i, j, 1), random(i, j, 2)),
    }
}

/// The lower triangle of a Hermitian matrix, NaN above the diagonal.
fn hermitian(i: usize, j: usize) -> Complex64 {
    match i.cmp(&j) {
        std::cmp::Ordering::Less => NAN,
        std::cmp::Ordering::Equal => Complex64::new(random(i, j, 3), 0.0),
        std::cmp::Ordering::Greater => Complex64::new(random(i, j, 3), random(i, j, 4)),
    }
}

/// A dense column-major matrix, for the reference results.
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

    /// `l^-1 self` for lower triangular `l`, or `l^-1 self` for upper
    /// triangular `l` if `upper`.
    fn solve(&self, l: &Self, upper: bool) -> Self {
        let n = self.rows;
        let mut x = self.clone();
        for j in 0..self.cols {
            for step in 0..n {
                let i = if upper { n - 1 - step } else { step };
                let solved = if upper { i + 1..n } else { 0..i };
                let sum: Complex64 = solved.map(|k| l.at(i, k) * x.data[k + j * n]).sum();
                x.data[i + j * n] = (x.data[i + j * n] - sum) / l.at(i, i);
            }
        }
        x
    }

    fn norm(&self) -> f64 {
        self.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
    }

    fn check(&self, reference: &Self, scale: &Self, order: usize, eps: f64, what: &str) {
        let difference = Self::from_fn(self.rows, self.cols, |i, j| {
            self.at(i, j) - reference.at(i, j)
        });
        let bound = 100.0 * order as f64 * eps;
        assert!(
            difference.norm() <= bound * scale.norm(),
            "{what}: {} above {bound}",
            difference.norm() / scale.norm()
        );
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

fn distribution(grid: &Grid<'_>, m: usize, n: usize, layout: Layout) -> Distribution {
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
        rows: axis(m, nr, r, layout.source.0),
        cols: axis(n, nc, c, layout.source.1),
    }
}

/// Call `f(local_index, row, col)` for the local elements.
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

fn local<T: Element>(dist: Distribution, entry: impl Fn(usize, usize) -> Complex64) -> Vec<T> {
    let (rows, cols) = dist.local_shape();
    let mut data = vec![T::default(); rows * cols];
    each(dist, |k, i, j| data[k] = T::new(entry(i, j)));
    data
}

/// The global matrix, with `keep` deciding which elements are taken.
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

/// Serial, parallel, mixed, repeated and throttled execution.
fn modes() -> [Options; 5] {
    let serial = Options {
        serial: true,
        ..Options::default()
    };
    let parallel = Options::default();
    let mixed = Options {
        serial: SimpleCommunicator::world().rank() % 2 == 0,
        ..Options::default()
    };
    let throttled = Options {
        live_limit: std::num::NonZeroUsize::new(3),
        ..Options::default()
    };
    [serial, parallel, mixed, parallel, throttled]
}

fn reduction<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>, n: usize, layout: Layout) {
    let dist = distribution(grid, n, n, layout);
    let a: Vec<T> = local(dist, hermitian);
    let l: Vec<T> = local(dist, factor);
    let ld = dist.local_shape().0.max(1);
    let mut first = None;
    for options in modes() {
        let (mut result, mut l_used) = (a.clone(), l.clone());
        let mut matrix_a = MatrixMut::from_scalapack(dist, &mut result, ld);
        let mut matrix_l = MatrixMut::from_scalapack(dist, &mut l_used, ld);
        gen_to_std(exec, options, grid, &mut matrix_a, &mut matrix_l);
        assert_eq!(all_bits(&l), all_bits(&l_used), "L modified");
        each(dist, |k, i, j| {
            if i < j {
                assert_eq!(bits(result[k]), bits(a[k]), "upper triangle");
            } else if i == j {
                assert_eq!(result[k].wide().im, 0.0, "diagonal");
            }
        });
        // The first run is checked against the reference, the others against it.
        // The condition must not differ between ranks: checking is collective.
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&result), "{layout:?} {options:?}");
            continue;
        }
        first = Some(all_bits(&result));
        let lower = |i: usize, j: usize| i >= j;
        let full = |x: Dense| {
            Dense::from_fn(n, n, |i, j| {
                if i >= j {
                    x.at(i, j)
                } else {
                    x.at(j, i).conj()
                }
            })
        };
        let c = full(gather(dist, &result, lower));
        let a = full(gather(dist, &a, lower));
        let l = gather(dist, &l, lower);
        // L^-1 A L^-H = (L^-1 (L^-1 A)^H)^H.
        let reference = a.solve(&l, false).adjoint().solve(&l, false).adjoint();
        c.check(&reference, &reference, n, T::EPS, "reduction");
        let back = l.mul(&c).mul(&l.adjoint());
        back.check(&a, &a, n, T::EPS, "back transformation");
    }
}

/// Solve on the diagonal block `range` of an `order x order` factor, for the
/// columns `1..1 + nrhs` of a larger matrix with its own column tiles.
fn solve<T: Element>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    order: usize,
    layout: Layout,
    range: Range<usize>,
    nrhs: usize,
) {
    let dist_l = distribution(grid, order, order, layout);
    let dist_b = Distribution {
        rows: dist_l.rows,
        cols: distribution(
            grid,
            order,
            nrhs + 2,
            Layout {
                tile: 2,
                block: 2,
                offset: 0,
                ..layout
            },
        )
        .cols,
    };
    let (m, cols) = (range.len(), 1..1 + nrhs);
    let l: Vec<T> = local(dist_l, factor);
    let b: Vec<T> = local(dist_b, |i, j| {
        Complex64::new(random(i, j, 5), random(i, j, 6))
    });
    let (ld_l, ld_b) = (dist_l.local_shape().0.max(1), dist_b.local_shape().0.max(1));
    let inside = |i: usize, j: usize| range.contains(&i) && cols.contains(&j);
    let mut first = None;
    for options in modes() {
        let (mut x, mut l_used) = (b.clone(), l.clone());
        let mut matrix_l = MatrixMut::from_scalapack(dist_l, &mut l_used, ld_l);
        let mut matrix_b = MatrixMut::from_scalapack(dist_b, &mut x, ld_b);
        solve_lower_adjoint(
            exec,
            options,
            grid,
            &mut matrix_l.submatrix_mut(range.clone(), range.clone()),
            &mut matrix_b.submatrix_mut(range.clone(), cols.clone()),
        );
        assert_eq!(all_bits(&l), all_bits(&l_used), "L modified");
        each(dist_b, |k, i, j| {
            if !inside(i, j) {
                assert_eq!(bits(x[k]), bits(b[k]), "outside the submatrix");
            }
        });
        if let Some(first) = &first {
            assert_eq!(first, &all_bits(&x), "{layout:?} {range:?} {options:?}");
            continue;
        }
        first = Some(all_bits(&x));
        if m == 0 || nrhs == 0 {
            continue;
        }
        let block = |x: Dense, col: usize, width: usize| {
            Dense::from_fn(m, width, |i, j| x.at(range.start + i, col + j))
        };
        let l = gather(dist_l, &l, |i, j| i >= j);
        let l = Dense::from_fn(m, m, |i, j| l.at(range.start + i, range.start + j));
        let x = block(gather(dist_b, &x, |_, _| true), 1, nrhs);
        let b = block(gather(dist_b, &b, |_, _| true), 1, nrhs);
        let reference = b.solve(&l.adjoint(), true);
        x.check(&reference, &reference, m, T::EPS, "solve");
        l.adjoint().mul(&x).check(&b, &b, m, T::EPS, "residual");
    }
}

fn scalar<T: Element>(grid: &Grid<'_>, exec: &mut Exec<'_>) {
    let (nr, nc) = grid.shape();
    let last = (nr as usize - 1, nc as usize - 1);
    let layout = |tile, block, offset, source| Layout {
        tile,
        block,
        offset,
        source,
    };
    let three = layout(3, 3, 0, last);
    for (n, layout) in [
        (0, three),
        // Smaller than the 2x2 and 2x3 grids.
        (1, layout(2, 2, 0, last)),
        (3, layout(4, 4, 0, last)),
        // Not a multiple of the tile size.
        (13, three),
        (13, layout(3, 3, 0, (0, 0))),
        // Several tiles per block, and a partial first tile.
        (13, layout(2, 4, 0, last)),
        (11, layout(3, 3, 2, last)),
        (24, layout(3, 3, 0, last)),
    ] {
        reduction::<T>(grid, exec, n, layout);
    }
    for (order, layout, range, nrhs) in [
        (1, three, 0..1, 1),
        (13, three, 0..13, 5),
        (13, layout(3, 3, 0, (0, 0)), 0..13, 5),
        (13, three, 2..11, 1),
        (13, layout(2, 4, 1, last), 6..13, 7),
        (24, three, 1..24, 9),
        (13, three, 4..4, 3),
        (13, three, 0..13, 0),
    ] {
        solve::<T>(grid, exec, order, layout, range, nrhs);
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
        .threads(2)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let mut exec = Exec::new(&pool, 2).unwrap();
    scalar::<f32>(&grid, &mut exec);
    scalar::<f64>(&grid, &mut exec);
    scalar::<Complex32>(&grid, &mut exec);
    scalar::<Complex64>(&grid, &mut exec);
}
