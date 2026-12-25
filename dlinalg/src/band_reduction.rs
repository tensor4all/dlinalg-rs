// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/reduction_to_band/impl.h (distributed
// CPU path) in DLA-Future at 09fe442.
//! Reduction of a Hermitian matrix to band form.

use std::sync::{Mutex, RwLock};

use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::matmul,
    traits::{
        ComplexField,
        math_utils::{abs1, imag, max, mul_real, real},
    },
};
use dlinalg_flow::{Chain, Data, Flow, Options, Priority, Stats, Use, run};
use mpi::collective::SystemOperation;
use threadteam::Exec;

use crate::{
    Axis, MatrixMut, Tile,
    mpi::{Communicator, Grid, Scalar},
    t_factor::t_factor,
};

/// Scalars supported by [`reduction_to_band`]: `f32`, `f64`, `c32` and `c64`.
pub trait BandScalar:
    Scalar
    + ComplexField<Real: Scalar + PartialEq>
    + Send
    + Sync
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::ops::MulAssign
    + 'static
{
    /// The value `0`.
    const ZERO: Self;
    /// The value `1`.
    const ONE: Self;
    /// The value `-1`.
    const MINUS_ONE: Self;
    /// The value `-1/2`.
    const MINUS_HALF: Self;
    /// Complex conjugate.
    fn conjugated(self) -> Self;
    /// The value with its imaginary part removed.
    fn real_only(self) -> Self;
    /// Divide by a real scale without squaring it or taking its reciprocal.
    fn divide_by_scale(self, scale: Self::Real) -> Self;
    /// The Householder reflector of a scaled column with head `x0` and squared norm
    /// `squares`: `(y, tau, alpha)`, where `y` replaces the head and `alpha`
    /// scales the tail. `None` for a zero column.
    fn reflector(x0: Self, squares: Self) -> Option<(Self, Self, Self)>;
}

macro_rules! real_scalar {
    ($t:ty) => {
        impl BandScalar for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const MINUS_ONE: Self = -1.0;
            const MINUS_HALF: Self = -0.5;
            fn conjugated(self) -> Self {
                self
            }
            fn real_only(self) -> Self {
                self
            }
            fn divide_by_scale(self, scale: Self) -> Self {
                self / scale
            }
            fn reflector(x0: Self, squares: Self) -> Option<(Self, Self, Self)> {
                if squares == 0.0 {
                    return None;
                }
                let norm = squares.sqrt();
                let y = if x0.is_sign_negative() { norm } else { -norm };
                Some((y, (y - x0) / y, 1.0 / (x0 - y)))
            }
        }
    };
}
real_scalar!(f32);
real_scalar!(f64);

macro_rules! complex_scalar {
    ($t:ty) => {
        impl BandScalar for $t {
            const ZERO: Self = <$t>::new(0.0, 0.0);
            const ONE: Self = <$t>::new(1.0, 0.0);
            const MINUS_ONE: Self = <$t>::new(-1.0, 0.0);
            const MINUS_HALF: Self = <$t>::new(-0.5, 0.0);
            fn conjugated(self) -> Self {
                self.conj()
            }
            fn real_only(self) -> Self {
                <$t>::new(self.re, 0.0)
            }
            fn divide_by_scale(self, scale: Self::Real) -> Self {
                self / scale
            }
            fn reflector(x0: Self, squares: Self) -> Option<(Self, Self, Self)> {
                if squares.re == 0.0 {
                    return None;
                }
                let norm = squares.re.sqrt();
                let y = if x0.re.is_sign_negative() {
                    norm
                } else {
                    -norm
                };
                let y = <$t>::new(y, 0.0);
                Some((y, (y - x0) / y.re, (x0 - y).inv()))
            }
        }
    };
}
complex_scalar!(colmat::c32);
complex_scalar!(colmat::c64);

/// Outcome of [`reduction_to_band`].
#[derive(Clone, Debug)]
pub struct BandReduction<T> {
    /// The scalar factors of the reflectors, one vector per panel. Panel `p`
    /// starts at column `p * band`. A vector is filled on the ranks of the
    /// process column owning the panel, and empty elsewhere.
    pub taus: Vec<Vec<T>>,
    /// Local execution counts.
    pub stats: Stats,
}

/// The part of one local tile inside the trailing matrix (or the panel).
#[derive(Clone, Copy)]
struct Sub {
    /// Global tile index in the whole matrix.
    global: usize,
    /// Local tile index in the whole matrix.
    local: usize,
    /// First element of the part inside the tile.
    offset: usize,
    /// Number of elements of the part.
    len: usize,
}

/// The local tiles of `axis` at or after element `start`.
fn subs(axis: Axis, rank: usize, tile: usize, start: usize) -> Vec<Sub> {
    (start / tile..axis.tiles())
        .filter(|&g| axis.tile_owner(g) == Some(rank))
        .map(|g| {
            let range = axis.tile_range(g).expect("tile in range");
            let offset = start.saturating_sub(range.start);
            Sub {
                global: g,
                local: axis.local_tile(g).expect("local tile"),
                offset,
                len: range.len() - offset,
            }
        })
        .collect()
}

type ATile<'env, T> = Data<Tile<'env, T>>;
type Buffer<T> = Data<Vec<T>>;
/// A window of a matrix tile: the tile, its first row and column, and its shape.
#[derive(Clone)]
struct Window<'env, T> {
    tile: ATile<'env, T>,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
}

impl<'env, T: BandScalar> Window<'env, T> {
    fn read<R>(&self, tile: &Tile<'env, T>, f: impl FnOnce(MatRef<'_, T>) -> R) -> R {
        let tile = tile.try_read().expect("unlocked matrix tile");
        f(tile
            .as_ref()
            .submatrix(self.row, self.col, self.rows, self.cols))
    }

    fn write<R>(&self, tile: &mut Tile<'env, T>, f: impl FnOnce(MatMut<'_, T>) -> R) -> R {
        let tile = tile.get_mut().expect("unpoisoned matrix tile");
        f(tile
            .as_mut()
            .submatrix_mut(self.row, self.col, self.rows, self.cols))
    }
}

/// Reduce the Hermitian matrix stored in the lower triangle of `matrix` to a
/// band matrix `B = Q^H A Q` of bandwidth `band`, in place.
///
/// On return the entries `(i, j)` with `0 <= i - j <= band` of `matrix` hold
/// the lower triangle of `B`. The entries with `i - j > band` hold the
/// reflectors: `Q = H_0 H_1 ...`, one reflector per column `j` with
/// `j < n - band - 1`, in column order, where `H_j = I - tau_j v_j v_j^H`,
/// `v_j` is zero above row `j + band`, one in that row, and stored in
/// `matrix(j + band + 1.., j)` below it. The strict upper triangle is neither
/// read nor written.
///
/// Collective over the grid: every rank passes its part of the same matrix and
/// the same `band`. Tasks run on `exec` through `dlinalg-flow`; the calling
/// thread performs the MPI calls. The results are bitwise equal for any number
/// of workers on the same process grid, given an MPI library whose reductions
/// are repeatable.
///
/// Panel columns are scaled by their maximum component magnitude
/// (`max(|re|, |im|)`) before summing squares and forming each reflector. For
/// any finite nonzero column (including signed zero, subnormal, and `MAX`
/// entries; bit-identical to `|x|` for real types), this keeps the scale
/// finite and at least one scaled component at magnitude 1, preventing
/// intermediate overflow and total norm underflow whenever the column norm
/// fits in the scalar type; components much smaller than the column maximum
/// (or their squares) can still underflow relative to the scale. As in
/// DLA-Future, an already banded input stays banded and within the error
/// bound, but signs may flip.
///
/// MPI errors end the job, as configured by [`Grid::flow_options`], which is
/// applied to `options`.
///
/// # Panics
/// Panics if the matrix is not square, its row and column tiles differ in size
/// or do not start on a tile boundary, `band` is zero or does not divide the
/// tile size, the matrix is not distributed over `grid`, or its order exceeds
/// `i32::MAX`.
pub fn reduction_to_band<T: BandScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix: &mut MatrixMut<'_, T>,
    band: usize,
) -> BandReduction<T> {
    let dist = matrix.distribution();
    let (rows, cols) = (dist.rows, dist.cols);
    let (nb, row_ranks, r, row_offset) = rows.layout();
    let (col_nb, col_ranks, c, col_offset) = cols.layout();
    let n = rows.len();
    assert_eq!(n, cols.len(), "band reduction requires a square matrix");
    assert!(i32::try_from(n).is_ok(), "matrix order exceeds i32::MAX");
    assert_eq!(nb, col_nb, "band reduction requires square tiles");
    assert_eq!(
        (row_offset, col_offset),
        (0, 0),
        "matrix must start on a tile boundary"
    );
    assert!(
        band > 0 && nb % band == 0,
        "band width must divide the tile size"
    );
    let (nr, nc) = grid.shape();
    let (gr, gc) = grid.coords();
    assert!(
        (row_ranks, col_ranks, r, c) == (nr as usize, nc as usize, gr as usize, gc as usize),
        "matrix is not distributed over this grid"
    );

    // A reflector of size one is not needed, also for complex scalars.
    let reflectors = n.saturating_sub(band.saturating_add(1));
    let panels = reflectors.div_ceil(band);
    let mut taus: Vec<Vec<T>> = vec![Vec::new(); panels];
    // Half of the workers, so that a panel does not wait for all earlier tasks.
    let width = exec.budget().get().saturating_sub(1).div_ceil(2).max(1);
    let options = grid.flow_options(options);
    let local_rows = rows.local_tiles();
    let stats = {
        let taus = &mut taus;
        // A reborrowing view, because `into_tiles` consumes it.
        let tiles = matrix.submatrix_mut(0..n, 0..n).into_tiles();
        run(exec, options, move |f| {
            let pipelines = match grid.pipelines(f, 2) {
                Ok(pipelines) => pipelines,
                Err(error) => panic!("{error}"),
            };
            let a: Vec<ATile<'_, T>> = tiles.into_iter().map(|t| f.register(t)).collect();
            let taus: Vec<Data<&mut Vec<T>>> = taus.iter_mut().map(|t| f.register(t)).collect();
            for (panel, taus) in taus.iter().enumerate() {
                let start = (panel + 1) * band;
                let first_col = panel * band;
                let k = band.min(reflectors - first_col);
                let col_tile = first_col / nb;
                let panel_col = cols.tile_owner(col_tile).expect("panel owner");
                let step = Step {
                    k,
                    rows: (r, row_ranks),
                    cols: (c, col_ranks),
                    panel_col,
                    row_axis: rows,
                    row_subs: subs(rows, r, nb, start),
                    col_subs: subs(cols, c, nb, start),
                    row: &pipelines.row[0],
                    col: &pipelines.col[0],
                };
                let v: Vec<Buffer<T>> = step.row_buffers(f);
                let w: Vec<Buffer<T>> = step.row_buffers(f);
                let t: Buffer<T> = f.register(Vec::new());
                if c == panel_col {
                    let local_col = cols.local_tile(col_tile).expect("local panel tile");
                    let windows: Vec<Window<'_, T>> = step
                        .row_subs
                        .iter()
                        .map(|s| Window {
                            tile: a[s.local + local_col * local_rows].clone(),
                            row: s.offset,
                            col: first_col % nb,
                            rows: s.len,
                            cols: band,
                        })
                        .collect();
                    let has_head = rows.tile_owner(start / nb) == Some(r);
                    let panel_chain = &pipelines.col[1];
                    factor_panel(
                        f,
                        panel_chain,
                        row_ranks,
                        windows.clone(),
                        has_head,
                        taus,
                        k,
                        band,
                        width,
                    );
                    for (i, (window, v)) in windows.into_iter().zip(&v).enumerate() {
                        copy_reflectors(f, window, v, k, has_head && i == 0);
                    }
                    let heights = step.row_subs.iter().map(|s| s.len);
                    let reflector_tiles = v.iter().cloned().zip(heights).collect();
                    t_factor(
                        f,
                        panel_chain,
                        row_ranks,
                        reflector_tiles,
                        taus,
                        k,
                        &t,
                        width,
                    );
                    for ((s, v), w) in step.row_subs.iter().zip(&v).zip(&w) {
                        let (vin, tin, out, m) = (v.clone(), t.clone(), w.clone(), s.len);
                        f.task(
                            Priority::High,
                            &[v.read(), t.read(), w.write()],
                            move |ctx| {
                                let mut out = ctx.write(&out);
                                out.resize(m * k, T::ZERO);
                                matmul(
                                    MatMut::from_column_major_slice_mut(&mut out, m, k),
                                    Accum::Add,
                                    MatRef::from_column_major_slice(&ctx.read(&vin), m, k),
                                    MatRef::from_column_major_slice(&ctx.read(&tin), k, k),
                                    T::ONE,
                                    Par::Seq,
                                );
                            },
                        );
                    }
                }
                let vt = step.broadcast(f, &v);
                let wt = step.broadcast(f, &w);
                let x = step.hemm(f, &a, &w, &wt);
                if c == panel_col {
                    step.correct_x(f, &v, &w, &x);
                }
                let xt = step.broadcast(f, &x);
                step.her2k(f, &a, &v, &vt, &x, &xt);
            }
        })
    };
    BandReduction { taus, stats }
}

/// The panel factorization gang. Its members are the only users of the panel
/// window between their barriers: member zero computes each reflector from all
/// tiles, then each tile is one part of `w` and of the trailing update.
#[allow(clippy::too_many_arguments)]
fn factor_panel<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    col: &Chain<Communicator<'env>>,
    col_ranks: usize,
    tiles: Vec<Window<'env, T>>,
    has_head: bool,
    taus: &Data<&'env mut Vec<T>>,
    k: usize,
    band: usize,
    width: usize,
) {
    let width = width.min(tiles.len()).max(1);
    let mut accesses: Vec<_> = tiles.iter().map(|w| w.tile.write()).collect();
    accesses.push(taus.write());
    accesses.push(col.exclusive());
    let parts: Vec<Mutex<Vec<T>>> = tiles.iter().map(|_| Mutex::new(Vec::new())).collect();
    let tau = Mutex::new(T::ZERO);
    let reduced = RwLock::new(Vec::new());
    let windows = tiles.clone();
    let (output, chain) = (taus.clone(), col.clone());
    f.gang(
        &accesses,
        move |_| width,
        move |member| {
            // Sum on all ranks of the process column.
            let all_reduce = |buffer: Vec<T>| {
                if col_ranks == 1 {
                    return Ok(buffer);
                }
                member.comm(
                    &chain,
                    move |comm| comm.all_reduce(SystemOperation::sum(), buffer),
                    |request| request.into_buffer(),
                )
            };
            let mine = || (member.index()..windows.len()).step_by(member.width());
            for j in 0..k {
                if member.index() == 0 {
                    // Scale by the column's maximum |re| or |im| before
                    // squaring, so every scaled component lies in [-1, 1] and
                    // at least one real or imaginary component has magnitude 1
                    // for any finite nonzero column.
                    let zero = real(&T::ZERO);
                    let mut scale = zero;
                    for (p, window) in windows.iter().enumerate() {
                        window.read(&member.read(&window.tile), |a| {
                            for i in if has_head && p == 0 { j } else { 0 }..a.nrows() {
                                scale = max(&scale, &component_abs_max(&a[(i, j)]));
                            }
                        });
                    }
                    if col_ranks > 1 {
                        let Ok(scales) = member.comm(
                            &chain,
                            move |comm| comm.all_reduce(SystemOperation::max(), vec![scale]),
                            |request| request.into_buffer(),
                        ) else {
                            return;
                        };
                        scale = scales[0];
                    }
                    if scale == zero {
                        scale = real(&T::ONE);
                    }
                    let mut x0 = T::ZERO;
                    let mut squares = T::ZERO;
                    for (p, window) in windows.iter().enumerate() {
                        window.read(&member.read(&window.tile), |a| {
                            let head = has_head && p == 0;
                            if head {
                                x0 = a[(j, j)].divide_by_scale(scale);
                            }
                            for i in if head { j } else { 0 }..a.nrows() {
                                let x = a[(i, j)].divide_by_scale(scale);
                                squares += x.conjugated() * x;
                            }
                        });
                    }
                    let Ok(sums) = all_reduce(vec![x0, squares]) else {
                        return;
                    };
                    let reflector = T::reflector(sums[0], sums[1]);
                    if let Some((y, _, alpha)) = reflector {
                        for (p, window) in windows.iter().enumerate() {
                            window.write(&mut member.write(&window.tile), |mut a| {
                                let head = has_head && p == 0;
                                if head {
                                    a[(j, j)] = mul_real(&y, &scale);
                                }
                                for i in if head { j + 1 } else { 0 }..a.nrows() {
                                    a[(i, j)] = a[(i, j)].divide_by_scale(scale) * alpha;
                                }
                            });
                        }
                    }
                    let value = reflector.map_or(T::ZERO, |(_, tau, _)| tau);
                    *tau.lock().unwrap() = value;
                    member.write(&output).push(value);
                }
                if member.barrier().is_err() {
                    return;
                }
                let tau = *tau.lock().unwrap();
                if tau == T::ZERO {
                    continue;
                }
                // Columns of the panel right of the reflector. Ranks without
                // tiles take part in the reduction all the same.
                let rest = band - (j + 1);
                if rest == 0 {
                    break;
                }
                // The band element is set aside to make the reflector head one.
                let mut band_element = None;
                for p in mine() {
                    let window = &windows[p];
                    window.write(&mut member.write(&window.tile), |mut a| {
                        let head = has_head && p == 0;
                        if head {
                            band_element = Some(a[(j, j)]);
                            a[(j, j)] = T::ONE;
                        }
                        let first = if head { j } else { 0 };
                        let m = a.nrows() - first;
                        let a = a.as_ref();
                        let mut w = vec![T::ZERO; rest];
                        matmul(
                            MatMut::from_column_major_slice_mut(&mut w, rest, 1),
                            Accum::Add,
                            a.submatrix(first, j + 1, m, rest).adjoint(),
                            a.submatrix(first, j, m, 1),
                            T::ONE,
                            Par::Seq,
                        );
                        *parts[p].lock().unwrap() = w;
                    });
                }
                if member.barrier().is_err() {
                    return;
                }
                if member.index() == 0 {
                    let mut sum = vec![T::ZERO; rest];
                    for part in &parts {
                        for (s, &x) in sum.iter_mut().zip(part.lock().unwrap().iter()) {
                            *s += x;
                        }
                    }
                    let Ok(sum) = all_reduce(sum) else {
                        return;
                    };
                    *reduced.write().unwrap() = sum;
                }
                if member.barrier().is_err() {
                    return;
                }
                let w = reduced.read().unwrap();
                for p in mine() {
                    let window = &windows[p];
                    window.write(&mut member.write(&window.tile), |a| {
                        let head = has_head && p == 0;
                        let first = if head { j } else { 0 };
                        let m = a.nrows() - first;
                        let (left, right) = a.split_at_col_mut(j + 1);
                        let mut left = left;
                        matmul(
                            right.submatrix_mut(first, 0, m, rest),
                            Accum::Add,
                            left.as_ref().submatrix(first, j, m, 1),
                            MatRef::from_column_major_slice(&w, rest, 1).adjoint(),
                            -tau.conjugated(),
                            Par::Seq,
                        );
                        if let Some(value) = band_element.filter(|_| head) {
                            left[(j, j)] = value;
                        }
                    });
                }
                drop(w);
                if member.barrier().is_err() {
                    return;
                }
            }
        },
    );
}

/// Copy the reflectors of one panel tile, made well formed in the head tile.
fn copy_reflectors<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    window: Window<'env, T>,
    v: &Buffer<T>,
    k: usize,
    head: bool,
) {
    let (tile, output) = (window.tile.clone(), v.clone());
    f.task(Priority::High, &[tile.read(), v.write()], move |ctx| {
        let mut out = ctx.write(&output);
        out.reserve(window.rows * k);
        window.read(&ctx.read(&window.tile), |a| {
            for j in 0..k {
                for i in 0..a.nrows() {
                    out.push(match (head, i.cmp(&j)) {
                        (true, std::cmp::Ordering::Less) => T::ZERO,
                        (true, std::cmp::Ordering::Equal) => T::ONE,
                        _ => a[(i, j)],
                    });
                }
            }
        });
    });
}

/// Broadcast `data` of `len` elements from `root`; other ranks receive into it.
fn broadcast<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    root: usize,
    is_root: bool,
    data: &Buffer<T>,
    len: usize,
) {
    let (input, output) = (data.clone(), data.clone());
    let access = [if is_root { data.read() } else { data.write() }];
    f.comm(
        chain,
        Use::Exclusive,
        &access,
        move |comm, ctx| {
            let buffer = if is_root {
                ctx.read(&input).clone()
            } else {
                vec![T::ZERO; len]
            };
            comm.broadcast(root as i32, buffer)
        },
        move |request, ctx| {
            let buffer = request.into_buffer();
            if !is_root {
                *ctx.write(&output) = buffer;
            }
        },
    );
}

/// Sum `data` of `len` elements onto `root`. An empty buffer counts as zero.
fn reduce<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    root: usize,
    is_root: bool,
    data: &Buffer<T>,
    len: usize,
) {
    let (input, output) = (data.clone(), data.clone());
    let access = [if is_root { data.write() } else { data.read() }];
    f.comm(
        chain,
        Use::Exclusive,
        &access,
        move |comm, ctx| {
            let mut buffer = ctx.read(&input).clone();
            buffer.resize(len, T::ZERO);
            comm.reduce(root as i32, SystemOperation::sum(), buffer)
        },
        move |request, ctx| {
            let buffer = request.into_buffer();
            if is_root {
                *ctx.write(&output) = buffer;
            }
        },
    );
}

/// What one panel step shares between its submissions. Buffers are
/// column-major, `k` wide, allocated by the task which first writes them and
/// freed with the last task using them.
struct Step<'a, 'env> {
    k: usize,
    /// Own row rank and number of process rows.
    rows: (usize, usize),
    /// Own column rank and number of process columns.
    cols: (usize, usize),
    panel_col: usize,
    row_axis: Axis,
    row_subs: Vec<Sub>,
    col_subs: Vec<Sub>,
    row: &'a Chain<Communicator<'env>>,
    col: &'a Chain<Communicator<'env>>,
}

impl<'env> Step<'_, 'env> {
    fn row_buffers<T: BandScalar>(&self, f: &mut Flow<'_, 'env>) -> Vec<Buffer<T>> {
        self.row_subs
            .iter()
            .map(|_| f.register(Vec::new()))
            .collect()
    }

    /// Rank row owning the diagonal tile of global tile `g`.
    fn diagonal_row(&self, g: usize) -> usize {
        self.row_axis.tile_owner(g).expect("diagonal owner")
    }

    fn row_index(&self, g: usize) -> Option<usize> {
        self.row_subs.iter().position(|s| s.global == g)
    }

    /// Broadcast a column panel held by the panel column along the process
    /// rows, then its transposed copy along the process columns. Returns the
    /// tiles indexed like the local columns.
    fn broadcast<T: BandScalar>(
        &self,
        f: &mut Flow<'_, 'env>,
        panel: &[Buffer<T>],
    ) -> Vec<Buffer<T>> {
        let (c, col_ranks) = self.cols;
        let (r, row_ranks) = self.rows;
        if col_ranks > 1 {
            for (s, tile) in self.row_subs.iter().zip(panel) {
                let is_root = c == self.panel_col;
                broadcast(f, self.row, self.panel_col, is_root, tile, s.len * self.k);
            }
        }
        self.col_subs
            .iter()
            .map(|s| {
                let root = self.diagonal_row(s.global);
                // The diagonal owner reuses its own tile.
                let tile = match self.row_index(s.global) {
                    Some(i) => panel[i].clone(),
                    None => f.register(Vec::new()),
                };
                if row_ranks > 1 {
                    broadcast(f, self.col, root, r == root, &tile, s.len * self.k);
                }
                tile
            })
            .collect()
    }

    /// `X = A W` with the lower triangle of the trailing matrix, reduced onto
    /// the panel column. Returns the tiles indexed like the local rows.
    fn hemm<T: BandScalar>(
        &self,
        f: &mut Flow<'_, 'env>,
        a: &[ATile<'env, T>],
        w: &[Buffer<T>],
        wt: &[Buffer<T>],
    ) -> Vec<Buffer<T>> {
        let k = self.k;
        let (c, col_ranks) = self.cols;
        let (r, row_ranks) = self.rows;
        let local_rows = self.row_axis.local_tiles();
        let x: Vec<Buffer<T>> = self.row_buffers(f);
        // Contributions to rows of other ranks, indexed like the local columns.
        let xt: Vec<Buffer<T>> = self
            .col_subs
            .iter()
            .map(|_| f.register(Vec::new()))
            .collect();
        for (i, row) in self.row_subs.iter().enumerate() {
            for (j, col) in self.col_subs.iter().enumerate() {
                if col.global > row.global {
                    continue;
                }
                let window = Window {
                    tile: a[row.local + col.local * local_rows].clone(),
                    row: row.offset,
                    col: col.offset,
                    rows: row.len,
                    cols: col.len,
                };
                if col.global == row.global {
                    accumulate(f, window, &w[i], &x[i], k, Product::Hermitian);
                } else {
                    accumulate(f, window.clone(), &wt[j], &x[i], k, Product::Direct);
                    let mirrored = self.row_index(col.global).map_or(&xt[j], |m| &x[m]);
                    accumulate(f, window, &w[i], mirrored, k, Product::Adjoint);
                }
            }
        }
        if row_ranks > 1 {
            for (j, s) in self.col_subs.iter().enumerate() {
                let root = self.diagonal_row(s.global);
                let data = self.row_index(s.global).map_or(&xt[j], |i| &x[i]);
                reduce(f, self.col, root, r == root, data, s.len * k);
            }
        }
        if col_ranks > 1 {
            for (s, x) in self.row_subs.iter().zip(&x) {
                let is_root = c == self.panel_col;
                reduce(f, self.row, self.panel_col, is_root, x, s.len * k);
            }
        }
        x
    }

    /// On the panel column: `X -= 1/2 V (W^H X)`.
    fn correct_x<T: BandScalar>(
        &self,
        f: &mut Flow<'_, 'env>,
        v: &[Buffer<T>],
        w: &[Buffer<T>],
        x: &[Buffer<T>],
    ) {
        let k = self.k;
        let w2: Buffer<T> = f.register(Vec::new());
        for ((s, w), x) in self.row_subs.iter().zip(w).zip(x) {
            let (w_in, x_in, out, m) = (w.clone(), x.clone(), w2.clone(), s.len);
            f.task(
                Priority::High,
                &[w.read(), x.read(), w2.write()],
                move |ctx| {
                    let mut out = ctx.write(&out);
                    out.resize(k * k, T::ZERO);
                    matmul(
                        MatMut::from_column_major_slice_mut(&mut out, k, k),
                        Accum::Add,
                        MatRef::from_column_major_slice(&ctx.read(&w_in), m, k).adjoint(),
                        MatRef::from_column_major_slice(&ctx.read(&x_in), m, k),
                        T::ONE,
                        Par::Seq,
                    );
                },
            );
        }
        if self.rows.1 > 1 {
            let (input, output) = (w2.clone(), w2.clone());
            f.comm(
                self.col,
                Use::Exclusive,
                &[w2.write()],
                move |comm, ctx| {
                    let mut buffer = ctx.read(&input).clone();
                    buffer.resize(k * k, T::ZERO);
                    comm.all_reduce(SystemOperation::sum(), buffer)
                },
                move |request, ctx| *ctx.write(&output) = request.into_buffer(),
            );
        }
        for ((s, v), x) in self.row_subs.iter().zip(v).zip(x) {
            let (v_in, w2_in, out, m) = (v.clone(), w2.clone(), x.clone(), s.len);
            f.task(
                Priority::High,
                &[v.read(), w2.read(), x.write()],
                move |ctx| {
                    matmul(
                        MatMut::from_column_major_slice_mut(&mut ctx.write(&out), m, k),
                        Accum::Add,
                        MatRef::from_column_major_slice(&ctx.read(&v_in), m, k),
                        MatRef::from_column_major_slice(&ctx.read(&w2_in), k, k),
                        T::MINUS_HALF,
                        Par::Seq,
                    );
                },
            );
        }
    }

    /// `A -= X V^H + V X^H` on the lower triangle of the trailing matrix.
    fn her2k<T: BandScalar>(
        &self,
        f: &mut Flow<'_, 'env>,
        a: &[ATile<'env, T>],
        v: &[Buffer<T>],
        vt: &[Buffer<T>],
        x: &[Buffer<T>],
        xt: &[Buffer<T>],
    ) {
        let k = self.k;
        let local_rows = self.row_axis.local_tiles();
        // The first column of the trailing matrix holds the next panels.
        let first = self.col_subs.first().map(|s| s.global);
        for (i, row) in self.row_subs.iter().enumerate() {
            for (j, col) in self.col_subs.iter().enumerate() {
                if col.global > row.global {
                    continue;
                }
                let priority = if Some(col.global) == first {
                    Priority::High
                } else {
                    Priority::Normal
                };
                let window = Window {
                    tile: a[row.local + col.local * local_rows].clone(),
                    row: row.offset,
                    col: col.offset,
                    rows: row.len,
                    cols: col.len,
                };
                let diagonal = row.global == col.global;
                let (vt, xt) = if diagonal {
                    (&v[i], &x[i])
                } else {
                    (&vt[j], &xt[j])
                };
                let (x_in, v_in, vt_in, xt_in) =
                    (x[i].clone(), v[i].clone(), vt.clone(), xt.clone());
                let accesses = [
                    x[i].read(),
                    v[i].read(),
                    vt.read(),
                    xt.read(),
                    window.tile.write(),
                ];
                let target = window.clone();
                f.task(priority, &accesses, move |ctx| {
                    let (m, n) = (target.rows, target.cols);
                    let x = ctx.read(&x_in);
                    let v = ctx.read(&v_in);
                    let x = MatRef::from_column_major_slice(&x, m, k);
                    let v = MatRef::from_column_major_slice(&v, m, k);
                    target.write(&mut ctx.write(&target.tile), |mut a| {
                        if diagonal {
                            let mut update = vec![T::ZERO; m * m];
                            let mut out = MatMut::from_column_major_slice_mut(&mut update, m, m);
                            matmul(out.as_mut(), Accum::Add, x, v.adjoint(), T::ONE, Par::Seq);
                            matmul(out.as_mut(), Accum::Add, v, x.adjoint(), T::ONE, Par::Seq);
                            for j in 0..m {
                                for i in j..m {
                                    a[(i, j)] -= out[(i, j)];
                                }
                                a[(j, j)] = a[(j, j)].real_only();
                            }
                        } else {
                            let vt = ctx.read(&vt_in);
                            let xt = ctx.read(&xt_in);
                            let vt = MatRef::from_column_major_slice(&vt, n, k);
                            let xt = MatRef::from_column_major_slice(&xt, n, k);
                            let mut a = a.as_mut();
                            matmul(
                                a.as_mut(),
                                Accum::Add,
                                x,
                                vt.adjoint(),
                                T::MINUS_ONE,
                                Par::Seq,
                            );
                            matmul(a, Accum::Add, v, xt.adjoint(), T::MINUS_ONE, Par::Seq);
                        }
                    });
                });
            }
        }
    }
}

/// How a stored tile of the trailing matrix multiplies `W`.
#[derive(Clone, Copy)]
enum Product {
    /// A diagonal tile, of which the lower triangle is stored.
    Hermitian,
    /// `A W`.
    Direct,
    /// `A^H W`.
    Adjoint,
}

/// `out += op(window) w`, allocating `out` on first use.
fn accumulate<'env, T: BandScalar>(
    f: &mut Flow<'_, 'env>,
    window: Window<'env, T>,
    w: &Buffer<T>,
    out: &Buffer<T>,
    k: usize,
    product: Product,
) {
    let (input, output) = (w.clone(), out.clone());
    let tile = window.tile.clone();
    let source = tile.clone();
    let accesses = [source.read(), w.read(), out.write()];
    f.task(Priority::High, &accesses, move |ctx| {
        let (m, n) = (window.rows, window.cols);
        let (out_rows, w_rows) = match product {
            Product::Adjoint => (n, m),
            _ => (m, n),
        };
        let w = ctx.read(&input);
        let w = MatRef::from_column_major_slice(&w, w_rows, k);
        let mut out = ctx.write(&output);
        out.resize(out_rows * k, T::ZERO);
        let out = MatMut::from_column_major_slice_mut(&mut out, out_rows, k);
        window.read(&ctx.read(&tile), |a| match product {
            Product::Direct => matmul(out, Accum::Add, a, w, T::ONE, Par::Seq),
            Product::Adjoint => matmul(out, Accum::Add, a.adjoint(), w, T::ONE, Par::Seq),
            Product::Hermitian => {
                let mut full = Vec::with_capacity(m * m);
                for j in 0..m {
                    for i in 0..m {
                        full.push(match i.cmp(&j) {
                            std::cmp::Ordering::Greater => a[(i, j)],
                            std::cmp::Ordering::Equal => a[(i, i)].real_only(),
                            std::cmp::Ordering::Less => a[(j, i)].conjugated(),
                        });
                    }
                }
                let full = MatRef::from_column_major_slice(&full, m, m);
                matmul(out, Accum::Add, full, w, T::ONE, Par::Seq);
            }
        });
    });
}

/// Largest absolute real or imaginary component of `value`.
///
/// Unlike `colmat::traits::math_utils::absmax`, which computes `|re| + |im|`
/// for complex scalars and can overflow near `MAX`, taking `max(|re|, |im|)`
/// stays finite for every finite scalar and is identical to `|value|` for real
/// types.
fn component_abs_max<T: ComplexField>(value: &T) -> T::Real {
    if const { T::IS_REAL } {
        abs1(value)
    } else {
        max(&abs1(&real(value)), &abs1(&imag(value)))
    }
}

#[cfg(test)]
mod tests;
