// Copyright (c) ETH Zurich
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Adapted from include/dlaf/eigensolver/band_to_tridiag/mc.h (local and
// distributed CPU paths) in DLA-Future at 09fe442.
//! Reduction of a Hermitian band matrix to tridiagonal form by bulge chasing.
//!
//! # Tasks
//!
//! DLA-Future runs each sweep as one long task which waits on a semaphore at
//! every step. Here tasks never wait (section 7 of the design): the columns of
//! the band are cut into blocks of `chunk` columns, and a sweep into chunks,
//! chunk `(s, J)` holding the steps of sweep `s` whose first column lies in
//! block `J`. A step writes `band` columns, so with `chunk >= band` the chunk
//! writes block `J` and at most the first columns of block `J + 1`. Submitting
//! sweep after sweep, the access order alone makes every chunk run after all
//! earlier work on its columns, with the same result as a sequential run.
//!
//! Across ranks the blocks are dealt in groups, block-cyclically over all ranks.
//! At a group boundary the first `band` columns of the next block (its head)
//! visit the previous rank for each chunk that needs them, and the reflector of
//! the sweep moves on to the next rank.

mod kernels;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

use colmat::MatRef;
use dlinalg_flow::{Chain, Data, Fatal, Flow, Options, Priority, Stats, Use, run};
use mpi::collective::SystemOperation;
use threadteam::Exec;

use crate::{
    BandScalar, Distribution, Matrix, MatrixMut,
    mpi::{Communicator, Grid, Pipelines, Scalar},
};

use kernels::{Reflector, Work, step};

/// Safety margin kept below `MPI_TAG_UB` when generating point-to-point tags.
const TAG_MARGIN: i32 = 64;
/// Maximum number of distinct tags cycled per directed rank pair.
const MAX_TAG_WINDOW: i32 = 4096;

/// Bounded point-to-point MPI tag counter keeping a margin below `MPI_TAG_UB`.
#[derive(Clone, Debug)]
struct TagCounter {
    next: i32,
    modulus: i32,
    upper_bound: i32,
}

impl TagCounter {
    fn new(tag_ub: i32) -> Result<Self, Fatal> {
        let upper_bound = tag_ub
            .checked_sub(TAG_MARGIN)
            .filter(|&bound| bound >= 0)
            .ok_or_else(|| {
                Fatal::new(format!(
                    "MPI_TAG_UB ({tag_ub}) is too small to keep a {TAG_MARGIN}-tag margin"
                ))
            })?;
        let modulus = upper_bound.saturating_add(1).min(MAX_TAG_WINDOW);
        Ok(Self {
            next: 0,
            modulus,
            upper_bound,
        })
    }

    fn next(&mut self) -> i32 {
        let tag = self.next;
        assert!(
            (0..=self.upper_bound).contains(&tag),
            "MPI tag {tag} exceeds safe bound {}",
            self.upper_bound
        );
        self.next += 1;
        if self.next == self.modulus {
            self.next = 0;
        }
        tag
    }
}

/// Per-pair bounded tags and reuse-serialization tokens for point-to-point
/// communication on a shared chain.
struct TagBook {
    template: TagCounter,
    counters: HashMap<(usize, usize), TagCounter>,
    tokens: HashMap<(usize, bool, i32), Data<()>>,
}

impl TagBook {
    fn new(template: TagCounter) -> Self {
        Self {
            template,
            counters: HashMap::new(),
            tokens: HashMap::new(),
        }
    }

    fn next_tag(&mut self, from: usize, to: usize) -> i32 {
        self.counters
            .entry((from, to))
            .or_insert_with(|| self.template.clone())
            .next()
    }

    fn next_send<'env>(&mut self, f: &mut Flow<'_, 'env>, me: usize, to: usize) -> (i32, Data<()>) {
        let tag = self.next_tag(me, to);
        let token = self
            .tokens
            .entry((to, true, tag))
            .or_insert_with(|| f.register(()))
            .clone();
        (tag, token)
    }

    fn next_recv<'env>(
        &mut self,
        f: &mut Flow<'_, 'env>,
        from: usize,
        me: usize,
    ) -> (i32, Data<()>) {
        let tag = self.next_tag(from, me);
        let token = self
            .tokens
            .entry((from, false, tag))
            .or_insert_with(|| f.register(()))
            .clone();
        (tag, token)
    }
}

/// The real type of a [`TridiagScalar`].
pub trait Real:
    Scalar + Default + Send + Sync + std::fmt::Debug + PartialEq + PartialOrd + 'static
{
    /// `0.0`.
    const ZERO: Self;
    /// `-0.0`, which unlike `0.0` leaves every value unchanged when added.
    const NEG_ZERO: Self;
    /// Magnitude above which kernel updates scale down before multiplying.
    const OVERFLOW_THRESHOLD: Self;
    /// Positive magnitude below which kernel updates scale up before multiplying.
    const UNDERFLOW_THRESHOLD: Self;
    /// Exact power-of-two factor (> 1) used to rescale away from underflow/overflow.
    const SCALE_UP: Self;
    /// Exact reciprocal of [`SCALE_UP`](Self::SCALE_UP).
    const SCALE_DOWN: Self;
    /// Maximum of two real values.
    fn max_value(self, other: Self) -> Self;
}

impl Real for f32 {
    const ZERO: Self = 0.0;
    const NEG_ZERO: Self = -0.0;
    const OVERFLOW_THRESHOLD: Self = f32::from_bits((127 + 60) << 23);
    const UNDERFLOW_THRESHOLD: Self = f32::from_bits((127 - 60) << 23);
    const SCALE_UP: Self = f32::from_bits((127 + 64) << 23);
    const SCALE_DOWN: Self = f32::from_bits((127 - 64) << 23);
    fn max_value(self, other: Self) -> Self {
        self.max(other)
    }
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    const NEG_ZERO: Self = -0.0;
    const OVERFLOW_THRESHOLD: Self = f64::from_bits((1023 + 500) << 52);
    const UNDERFLOW_THRESHOLD: Self = f64::from_bits((1023 - 500) << 52);
    const SCALE_UP: Self = f64::from_bits((1023 + 512) << 52);
    const SCALE_DOWN: Self = f64::from_bits((1023 - 512) << 52);
    fn max_value(self, other: Self) -> Self {
        self.max(other)
    }
}

/// Scalars supported by [`band_to_tridiagonal`]: `f32`, `f64`, `c32` and `c64`.
pub trait TridiagScalar: BandScalar {
    /// The type of the entries of the tridiagonal matrix.
    type Float: Real;
    /// Whether the scalar is complex, which needs one more sweep.
    const COMPLEX: bool;
    /// The real part.
    fn real_part(self) -> Self::Float;
    /// Maximum of `|re|` and `|im|`.
    fn max_component(self) -> Self::Float;
    /// Multiply by a real factor.
    fn scale_real(self, factor: Self::Float) -> Self;
    /// Whether this scalar is zero.
    fn is_zero(self) -> bool;
    /// The reflector `H = I - tau v v^H` with `H^H x = (beta, 0, ..)` and real
    /// `beta`, as LAPACK `larfg`: `x[0]` becomes `beta`, `x[1..]` the reflector
    /// without its leading one; returns `tau`.
    fn larfg(x: &mut [Self]) -> Self;
}

macro_rules! tridiag_scalar {
    ($t:ty, $f:ty, $complex:literal, $parts:expr, $join:expr) => {
        impl TridiagScalar for $t {
            type Float = $f;
            const COMPLEX: bool = $complex;
            fn real_part(self) -> $f {
                let parts: fn($t) -> ($f, $f) = $parts;
                parts(self).0
            }
            fn max_component(self) -> $f {
                let parts: fn($t) -> ($f, $f) = $parts;
                let (re, im) = parts(self);
                re.abs().max(im.abs())
            }
            fn scale_real(self, factor: $f) -> Self {
                let parts: fn($t) -> ($f, $f) = $parts;
                let join: fn($f, $f) -> $t = $join;
                let (re, im) = parts(self);
                join(re * factor, im * factor)
            }
            fn is_zero(self) -> bool {
                let parts: fn($t) -> ($f, $f) = $parts;
                let (re, im) = parts(self);
                re == 0.0 && im == 0.0
            }
            fn larfg(x: &mut [Self]) -> Self {
                let parts: fn($t) -> ($f, $f) = $parts;
                let join: fn($f, $f) -> $t = $join;
                let (head, tail) = x.split_first_mut().expect("nonempty reflector");
                let (re, im) = parts(*head);
                let tail_scale = tail.iter().fold(0.0 as $f, |m, &x| {
                    let (a, b) = parts(x);
                    m.max(a.abs()).max(b.abs())
                });
                if tail_scale == 0.0 && im == 0.0 {
                    return join(0.0, 0.0);
                }
                // Work in scaled coordinates so at least one component has
                // magnitude 1 and |sbeta| >= 1, preventing overflow in
                // beta - re / re - beta near MAX as well as reciprocal overflow
                // for tiny inputs; only beta is rescaled back.
                let scale = tail_scale.max(re.abs()).max(im.abs());
                let (sre, sim) = (re / scale, im / scale);
                let mut squares = sre * sre + sim * sim;
                for x in tail.iter_mut() {
                    let (a, b) = parts(*x);
                    let (sa, sb) = (a / scale, b / scale);
                    squares += sa * sa + sb * sb;
                    *x = join(sa, sb);
                }
                let sbeta = -squares.sqrt().copysign(sre);
                let tau = join((sbeta - sre) / sbeta, -sim / sbeta);
                // 1 / (alpha - beta) by Smith's method; the real part dominates.
                let real = sre - sbeta;
                let ratio = sim / real;
                let denominator = real + sim * ratio;
                let inverse = join(1.0 / denominator, -ratio / denominator);
                for x in tail.iter_mut() {
                    *x *= inverse;
                }
                *head = join(sbeta * scale, 0.0);
                tau
            }
        }
    };
}
tridiag_scalar!(f32, f32, false, |x| (x, 0.0), |re, _| re);
tridiag_scalar!(f64, f64, false, |x| (x, 0.0), |re, _| re);
tridiag_scalar!(colmat::c32, f32, true, |x| (x.re, x.im), colmat::c32::new);
tridiag_scalar!(colmat::c64, f64, true, |x| (x.re, x.im), colmat::c64::new);

/// Block widths of [`band_to_tridiagonal`], in columns. `None` chooses a
/// default. They change the speed, not the meaning of the result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BulgeBlocks {
    /// Columns per task block; at least the band width.
    pub chunk: Option<usize>,
    /// Columns a rank owns in one piece, rounded up to a multiple of `chunk`.
    pub distributed: Option<usize>,
}

/// Outcome of [`band_to_tridiagonal`].
#[derive(Debug)]
pub struct Tridiagonal<T: TridiagScalar> {
    /// The `n` diagonal entries, on every rank.
    pub diagonal: Vec<T::Float>,
    /// The `n - 1` subdiagonal entries, on every rank.
    pub off_diagonal: Vec<T::Float>,
    /// The reflectors, distributed like the input matrix; see
    /// [`band_to_tridiagonal`].
    pub reflectors: Matrix<T>,
    /// Local execution counts.
    pub stats: Stats,
}

/// How sweeps and columns are cut and dealt. The same on every rank.
#[derive(Clone, Copy)]
struct Layout {
    n: usize,
    band: usize,
    chunk: usize,
    /// Blocks per group.
    group: usize,
    ranks: usize,
    complex: bool,
}

impl Layout {
    fn sweeps(self) -> usize {
        self.n.saturating_sub(if self.complex { 1 } else { 2 })
    }

    fn steps(self, sweep: usize) -> usize {
        // With band width one, and in the last complex sweep, a step leaves
        // no bulge behind.
        if self.band == 1 || sweep + 2 == self.n {
            1
        } else {
            (self.n - sweep - 2).div_ceil(self.band)
        }
    }

    /// First column (and row minus one band) of a step.
    fn step_col(self, sweep: usize, step: usize) -> usize {
        sweep + 1 + step * self.band
    }

    fn blocks(self) -> usize {
        self.n.div_ceil(self.chunk)
    }

    fn start(self, block: usize) -> usize {
        block * self.chunk
    }

    fn len(self, block: usize) -> usize {
        self.chunk.min(self.n - self.start(block))
    }

    fn owner(self, block: usize) -> usize {
        block / self.group % self.ranks
    }

    /// Columns of a block which are kept apart, to visit the previous rank:
    /// `band` of them, or all of a block narrower than two bands, so that no
    /// step crosses more than two pieces.
    fn head(self, block: usize) -> usize {
        let len = self.len(block);
        if block == 0 || self.owner(block - 1) == self.owner(block) {
            0
        } else if len < 2 * self.band {
            len
        } else {
            self.band
        }
    }

    fn first_block(self, sweep: usize) -> usize {
        sweep / self.chunk
    }

    fn last_block(self, sweep: usize) -> usize {
        self.step_col(sweep, self.steps(sweep) - 1) / self.chunk
    }

    /// The steps of a sweep starting in `block`.
    fn chunk_steps(self, sweep: usize, block: usize) -> std::ops::Range<usize> {
        let before = |col: usize| col.saturating_sub(sweep + 1).div_ceil(self.band);
        let steps = self.steps(sweep);
        before(self.start(block)).min(steps)..before(self.start(block) + self.chunk).min(steps)
    }

    /// Whether the chunk writes columns of the next block.
    fn reaches_next(self, sweep: usize, block: usize) -> bool {
        let steps = self.chunk_steps(sweep, block);
        !steps.is_empty() && {
            let j = self.step_col(sweep, steps.end - 1);
            j + self.band.min(self.n - j) > self.start(block) + self.chunk
        }
    }

    /// First row of the stored reflector of a step, in the column `sweep`.
    fn reflector_row(self, sweep: usize, step: usize) -> usize {
        (sweep / self.band + step) * self.band
    }

    /// The reflectors computed by rank `from` and stored by rank `to`, in the
    /// order in which they are exchanged.
    fn reflectors(
        self,
        dist: Distribution,
        cols: usize,
        from: usize,
        to: usize,
    ) -> impl Iterator<Item = (usize, usize)> {
        (0..self.sweeps()).flat_map(move |sweep| {
            (0..self.steps(sweep))
                .filter(move |&k| {
                    let block = self.step_col(sweep, k) / self.chunk;
                    let row = self.reflector_row(sweep, k);
                    let (r, c) = (
                        dist.rows.element_owner(row).expect("row in range"),
                        dist.cols.element_owner(sweep).expect("column in range"),
                    );
                    self.owner(block) == from && r * cols + c == to
                })
                .map(move |k| (sweep, k))
        })
    }

    /// The band entries held by rank `from` of the input and needed by rank
    /// `to`: `(block, row, column)`.
    fn entries(
        self,
        dist: Distribution,
        cols: usize,
        from: usize,
        to: usize,
    ) -> impl Iterator<Item = (usize, usize, usize)> {
        (0..self.blocks())
            .filter(move |&block| self.owner(block) == to)
            .flat_map(move |block| {
                (self.start(block)..self.start(block) + self.len(block)).flat_map(move |j| {
                    (j..self.n.min(j + self.band + 1))
                        .filter(move |&i| {
                            let (r, c) = dist.owner(i, j).expect("entry in range");
                            r * cols + c == from
                        })
                        .map(move |i| (block, i, j))
                })
            })
    }
}

/// The compact columns of one block, or of its head or remaining body.
type Piece<T> = Data<Vec<T>>;

/// What this rank holds of a block.
struct Block<T> {
    head: Option<Piece<T>>,
    body: Option<Piece<T>>,
}

/// Pieces of adjacent columns, each with its first column.
type Pieces<T> = Vec<(usize, Piece<T>)>;

/// The `n` compact columns starting at `col`, as the part in the piece holding
/// column `col`, its number of columns, and the part in the next piece.
fn window<'a, T>(
    pieces: &'a mut [(usize, &mut Vec<T>)],
    col: usize,
    n: usize,
    width: usize,
) -> (&'a mut [T], usize, &'a mut [T]) {
    let at = pieces
        .iter()
        .position(|(first, data)| *first <= col && col < first + data.len() / width)
        .expect("window columns are held");
    let (before, after) = pieces.split_at_mut(at + 1);
    let (first, data) = &mut before[at];
    let head = &mut data[(col - *first) * width..];
    let n1 = n.min(head.len() / width);
    let tail: &mut [T] = if n1 < n {
        // The body of a block which is all head is empty.
        let (_, next) = after
            .iter_mut()
            .find(|(_, data)| !data.is_empty())
            .expect("next columns are held");
        &mut next[..(n - n1) * width]
    } else {
        &mut []
    };
    (&mut head[..n1 * width], n1, tail)
}

/// The steps of `sweep` which start in `block`, after its first reflector if
/// the sweep begins there.
fn chase<T: TridiagScalar>(
    layout: Layout,
    sweep: usize,
    block: usize,
    pieces: &mut [(usize, &mut Vec<T>)],
    reflector: &mut Reflector<T>,
    stored: &mut Vec<T>,
) {
    let Layout { n, band, .. } = layout;
    let width = 2 * band;
    let mut work = Work::new(band);
    if block == layout.first_block(sweep) {
        let len = band.min(n - sweep - 1);
        let (column, ..) = window(pieces, sweep, 1, width);
        reflector.start(column, len);
    }
    let steps = layout.chunk_steps(sweep, block);
    stored.reserve(steps.len() * band);
    for k in steps {
        let j = layout.step_col(sweep, k);
        let len = band.min(n - j);
        let below = band.min(n.saturating_sub(band + j));
        // The reflector applied by this step, with tau in place of the one.
        stored.push(reflector.tau);
        stored.extend_from_slice(&reflector.v[1..len]);
        stored.resize(stored.len() + band - len, T::ZERO);
        let (head, n1, tail) = window(pieces, j, len, width);
        step(head, tail, n1, band, len, below, reflector, &mut work);
    }
}

/// Send a copy of `data`, or of what `pack` makes of it.
fn send<'env, T: TridiagScalar, D: Send + Sync + 'env>(
    f: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    peer: usize,
    tag: i32,
    data: &Data<D>,
    extra: &[&Data<()>],
    pack: impl FnOnce(&D) -> Vec<T> + 'env,
) {
    let input = data.clone();
    let mut accesses = vec![data.read()];
    accesses.extend(extra.iter().map(|token| token.write()));
    f.comm(
        chain,
        Use::Shared,
        &accesses,
        move |comm, ctx| comm.send(peer as i32, tag, pack(&ctx.read(&input))),
        |_, _| {},
    );
}

/// Receive `len` elements and hand them to `unpack`.
#[allow(clippy::too_many_arguments)]
fn receive<'env, T: TridiagScalar, D: Send + Sync + 'env>(
    f: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    peer: usize,
    tag: i32,
    len: usize,
    data: &Data<D>,
    extra: &[&Data<()>],
    unpack: impl FnOnce(Vec<T>, &mut D) + 'env,
) {
    let output = data.clone();
    let mut accesses = vec![data.write()];
    accesses.extend(extra.iter().map(|token| token.write()));
    f.comm(
        chain,
        Use::Shared,
        &accesses,
        move |comm, _| comm.receive(peer as i32, tag, vec![T::ZERO; len]),
        move |request, ctx| unpack(request.into_buffer(), &mut ctx.write(&output)),
    );
}

/// Reduce the Hermitian band matrix `A` of bandwidth `band`, stored in the
/// entries `(i, j)` with `0 <= i - j <= band` of `matrix`, to a real symmetric
/// tridiagonal matrix `T = Q^H A Q`. Other entries are not read; `matrix` is not
/// changed. It is meant to take the result of
/// [`reduction_to_band`](crate::reduction_to_band).
///
/// `Q` is the product `H_{0,0} H_{0,1} ... H_{1,0} ...` over the sweeps
/// `s = 0, 1, ..` (`n - 2` of them for real and `n - 1` for complex scalars) and
/// their steps `k`, with `H = I - tau v v^H`. The reflector of step `k` of sweep
/// `s` acts on the rows from `s + 1 + k * band`, `min(band, n - s - 1 - k *
/// band)` of them, and is stored in column `s` of
/// [`Tridiagonal::reflectors`] from row `(s / band + k) * band` on: `tau` there,
/// followed by `v` without its leading one. The other entries are zero. A sweep
/// has `ceil((n - s - 2) / band)` steps, except that it has one step for band
/// width one and for `s = n - 2`.
///
/// Collective over the grid. Tasks run on `exec` through `dlinalg-flow`; the
/// calling thread performs the MPI calls. The results are bitwise equal for any
/// number of workers. MPI pipeline setup errors are coordinated across `grid`
/// and returned as `Err` before any work is submitted; runtime MPI errors
/// during execution end the job, as configured by [`Grid::flow_options`], which
/// is applied to `options`.
///
/// # Errors
/// Returns an error if MPI pipeline setup or tag-bound validation fails on this
/// rank or a peer rank.
///
/// # Panics
/// Panics if the matrix is not square, its row and column tiles differ in size
/// or do not start on a tile boundary, `band` is zero or does not divide the
/// tile size, `blocks.chunk` is smaller than `band`, the matrix is not
/// distributed over `grid`, or its order exceeds `i32::MAX`.
pub fn band_to_tridiagonal<T: TridiagScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'_>,
    matrix: &MatrixMut<'_, T>,
    band: usize,
    blocks: BulgeBlocks,
) -> Result<Tridiagonal<T>, Fatal> {
    let (layout, me, dist, col_ranks, n) = validate_inputs(grid, matrix, band, blocks);
    let tags = grid.coordinate_result(TagCounter::new(grid.tag_upper_bound()))?;
    let comms = grid.prepare_full_pipelines(2)?;
    let options = grid.flow_options(options);

    // d in the first half, e in the second.
    let mut tridiagonal = vec![T::Float::NEG_ZERO; 2 * n];
    let mut incoming: Vec<Vec<T>> = vec![Vec::new(); layout.ranks];
    let stats = {
        let local = matrix.local();
        let tridiagonal = &mut tridiagonal;
        let incoming = &mut incoming;
        run(exec, options, move |f| {
            let full: Vec<_> = comms.into_iter().map(|comm| f.chain(comm)).collect();
            submit(
                f,
                &full[0],
                &full[1],
                tags,
                layout,
                me,
                dist,
                local,
                tridiagonal,
                incoming,
            );
        })
    };

    Ok(assemble_output(
        dist,
        layout,
        me,
        col_ranks,
        n,
        tridiagonal,
        incoming,
        stats,
    ))
}

/// Like [`band_to_tridiagonal`], using `setup_pipelines` to construct the MPI
/// pipelines.
///
/// Setup failures are coordinated across `grid` via [`Grid::coordinate_result`]
/// before any communication or compute tasks are submitted, so if any rank
/// fails setup, every rank returns `Err` without entering subsequent
/// collectives alone.
///
/// # Errors
/// Returns an error if `setup_pipelines` fails, returns fewer than two
/// full-grid pipelines, `MPI_TAG_UB` is too small for the tag safety margin, or
/// a peer rank fails setup.
///
/// # Panics
/// Panics under the same matrix and block preconditions as
/// [`band_to_tridiagonal`].
pub fn band_to_tridiagonal_with_pipelines<'mpi, T: TridiagScalar>(
    exec: &mut Exec<'_>,
    options: Options,
    grid: &Grid<'mpi>,
    matrix: &MatrixMut<'_, T>,
    band: usize,
    blocks: BulgeBlocks,
    setup_pipelines: impl for<'a, 'env> FnOnce(
        &'env Grid<'mpi>,
        &mut Flow<'a, 'env>,
    ) -> Result<Pipelines<'mpi>, Fatal>,
) -> Result<Tridiagonal<T>, Fatal> {
    let (layout, me, dist, col_ranks, n) = validate_inputs(grid, matrix, band, blocks);
    let options = grid.flow_options(options);

    // d in the first half, e in the second.
    let mut tridiagonal = vec![T::Float::NEG_ZERO; 2 * n];
    let mut incoming: Vec<Vec<T>> = vec![Vec::new(); layout.ranks];
    let mut setup_error: Option<Fatal> = None;
    let stats = {
        let local = matrix.local();
        let tridiagonal = &mut tridiagonal;
        let incoming = &mut incoming;
        let setup_error = &mut setup_error;
        run(exec, options, move |f| {
            let local_setup = setup_pipelines(grid, f).and_then(|pipelines| {
                if pipelines.full.len() < 2 {
                    return Err(Fatal::new(
                        "band_to_tridiagonal requires at least two full-grid MPI pipelines",
                    ));
                }
                let tags = TagCounter::new(grid.tag_upper_bound())?;
                Ok((pipelines, tags))
            });
            let (pipelines, tags) = match grid.coordinate_result(local_setup) {
                Ok(ready) => ready,
                Err(error) => {
                    *setup_error = Some(error);
                    return;
                }
            };
            submit(
                f,
                &pipelines.full[0],
                &pipelines.full[1],
                tags,
                layout,
                me,
                dist,
                local,
                tridiagonal,
                incoming,
            );
        })
    };
    if let Some(error) = setup_error {
        return Err(error);
    }

    Ok(assemble_output(
        dist,
        layout,
        me,
        col_ranks,
        n,
        tridiagonal,
        incoming,
        stats,
    ))
}

fn validate_inputs<T: TridiagScalar>(
    grid: &Grid<'_>,
    matrix: &MatrixMut<'_, T>,
    band: usize,
    blocks: BulgeBlocks,
) -> (Layout, usize, Distribution, usize, usize) {
    let dist = matrix.distribution();
    let (nb, row_ranks, r, row_offset) = dist.rows.layout();
    let (col_nb, col_ranks, c, col_offset) = dist.cols.layout();
    let n = dist.rows.len();
    assert_eq!(n, dist.cols.len(), "tridiagonalization of a square matrix");
    assert!(i32::try_from(n).is_ok(), "matrix order exceeds i32::MAX");
    assert_eq!(nb, col_nb, "tridiagonalization requires square tiles");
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

    let chunk = blocks.chunk.unwrap_or_else(|| default_chunk(band));
    assert!(chunk >= band, "a task block is narrower than the band");
    // DLA-Future deals the band in blocks of 8192 columns.
    let distributed = blocks.distributed.unwrap_or(8192);
    let layout = Layout {
        n,
        band,
        chunk,
        group: distributed.div_ceil(chunk).max(1),
        ranks: row_ranks * col_ranks,
        complex: T::COMPLEX,
    };
    let me = r * col_ranks + c;
    (layout, me, dist, col_ranks, n)
}

#[allow(clippy::too_many_arguments)]
fn assemble_output<T: TridiagScalar>(
    dist: Distribution,
    layout: Layout,
    me: usize,
    col_ranks: usize,
    n: usize,
    mut tridiagonal: Vec<T::Float>,
    incoming: Vec<Vec<T>>,
    stats: Stats,
) -> Tridiagonal<T> {
    let mut reflectors = Matrix::new(dist, T::ZERO);
    {
        let mut view = reflectors.view_mut();
        let mut out = view.local_mut();
        for (from, data) in incoming.iter().enumerate() {
            for ((sweep, k), v) in layout
                .reflectors(dist, col_ranks, from, me)
                .zip(data.chunks_exact(layout.band))
            {
                let row = layout.reflector_row(sweep, k);
                let len = layout.band.min(n - layout.step_col(sweep, k));
                let lj = dist.cols.local_element(sweep).expect("local column");
                for (i, &x) in v[..len].iter().enumerate() {
                    let li = dist.rows.local_element(row + i).expect("local row");
                    out[(li, lj)] = x;
                }
            }
        }
    }
    let off_diagonal = tridiagonal[n..n + n.saturating_sub(1)].to_vec();
    tridiagonal.truncate(n);
    Tridiagonal {
        diagonal: tridiagonal,
        off_diagonal,
        reflectors,
        stats,
    }
}

/// The task block width which was fastest, or close to it, for band widths
/// 16 to 128 (see section 7 of the design).
fn default_chunk(band: usize) -> usize {
    (2 * band).max(256)
}

/// The program of this rank, a part of one program for all ranks.
#[allow(clippy::too_many_arguments)]
fn submit<'env, T: TridiagScalar>(
    f: &mut Flow<'_, 'env>,
    chain: &Chain<Communicator<'env>>,
    reduce_chain: &Chain<Communicator<'env>>,
    tag_counter: TagCounter,
    layout: Layout,
    me: usize,
    dist: Distribution,
    local: MatRef<'_, T>,
    tridiagonal: &'env mut Vec<T::Float>,
    incoming: &'env mut [Vec<T>],
) {
    let Layout { n, band, ranks, .. } = layout;
    let cols = dist.cols.layout().1;
    let width = 2 * band;
    let mut tags = TagBook::new(tag_counter);
    // A diagonal entry of a Hermitian matrix is real.
    let entry = |i: usize, j: usize| {
        let x = local[(
            dist.rows.local_element(i).expect("local row"),
            dist.cols.local_element(j).expect("local column"),
        )];
        if i == j { x.real_only() } else { x }
    };

    // The band, copied from the input into the blocks of their owners.
    let mut mine: Vec<(usize, Vec<T>, Vec<T>)> = (0..layout.blocks())
        .filter(|&block| layout.owner(block) == me)
        .map(|block| {
            let head = layout.head(block);
            (
                block,
                vec![T::ZERO; head * width],
                vec![T::ZERO; (layout.len(block) - head) * width],
            )
        })
        .collect();
    let slot = move |block: usize, i: usize, j: usize| {
        let column = j - layout.start(block);
        let head = layout.head(block);
        if column < head {
            (false, column * width + i - j)
        } else {
            (true, (column - head) * width + i - j)
        }
    };
    let position: HashMap<usize, usize> = mine.iter().enumerate().map(|(p, m)| (m.0, p)).collect();
    for (block, i, j) in layout.entries(dist, cols, me, me) {
        let (body, at) = slot(block, i, j);
        let piece = &mut mine[position[&block]];
        if body {
            piece.2[at] = entry(i, j);
        } else {
            piece.1[at] = entry(i, j);
        }
    }

    let mut blocks: Vec<Block<T>> = (0..layout.blocks())
        .map(|_| Block {
            head: None,
            body: None,
        })
        .collect();
    for (block, head, body) in mine {
        blocks[block] = Block {
            head: (!head.is_empty()).then(|| f.register(head)),
            body: Some(f.register(body)),
        };
    }
    // Room for the visiting heads of the blocks of the next rank.
    for block in 1..layout.blocks() {
        if layout.head(block) > 0 && layout.owner(block - 1) == me {
            blocks[block].head = Some(f.register(vec![T::ZERO; layout.head(block) * width]));
        }
    }

    for to in (0..ranks).filter(|&to| to != me) {
        let data: Vec<T> = layout
            .entries(dist, cols, me, to)
            .map(|(_, i, j)| entry(i, j))
            .collect();
        if !data.is_empty() {
            let data = f.register(data);
            let (tag, token) = tags.next_send(f, me, to);
            send(f, chain, to, tag, &data, &[&token], Clone::clone);
        }
    }
    for from in (0..ranks).filter(|&from| from != me) {
        let len = layout.entries(dist, cols, from, me).count();
        if len == 0 {
            continue;
        }
        let (tag, token) = tags.next_recv(f, from, me);
        let pieces: Vec<(usize, Option<Piece<T>>, Piece<T>)> = blocks
            .iter()
            .enumerate()
            .filter_map(|(block, b)| {
                b.body
                    .clone()
                    .map(|body| (block, b.head.clone(), body))
                    .filter(|_| layout.owner(block) == me)
            })
            .collect();
        let mut accesses: Vec<_> = pieces
            .iter()
            .flat_map(|(_, head, body)| head.iter().chain([body]).map(Data::write))
            .collect();
        accesses.push(token.write());
        let targets = pieces.clone();
        f.comm(
            chain,
            Use::Shared,
            &accesses,
            move |comm, _| comm.receive(from as i32, tag, vec![T::ZERO; len]),
            move |request, ctx| {
                let data = request.into_buffer();
                let mut guards: HashMap<usize, _> = targets
                    .iter()
                    .map(|(block, head, body)| {
                        let head = head.as_ref().map(|h| ctx.write(h));
                        (*block, (head, ctx.write(body)))
                    })
                    .collect();
                for ((block, i, j), x) in layout.entries(dist, cols, from, me).zip(data) {
                    let (body, at) = slot(block, i, j);
                    let guard = guards.get_mut(&block).expect("owned block");
                    if body {
                        guard.1[at] = x;
                    } else {
                        guard.0.as_mut().expect("block head")[at] = x;
                    }
                }
            },
        );
    }

    // The sweeps, in the order of a sequential run.
    let mut chunks: HashMap<(usize, usize), Data<Vec<T>>> = HashMap::new();
    // One token per block boundary keeps the reflectors of successive sweeps in
    // order between two ranks.
    let tokens: Vec<Data<()>> = (0..layout.blocks()).map(|_| f.register(())).collect();
    for sweep in 0..layout.sweeps() {
        let mut state: Option<Data<Reflector<T>>> = None;
        for block in layout.first_block(sweep)..=layout.last_block(sweep) {
            let owner = layout.owner(block);
            let next = block + 1;
            let reaches = layout.reaches_next(sweep, block);
            // The head of the next block visits this block's owner.
            let visit = (reaches && layout.head(next) > 0).then(|| layout.owner(next));
            let onward = (block < layout.last_block(sweep) && layout.owner(next) != owner)
                .then(|| layout.owner(next));
            let head_len = visit.map_or(0, |_| layout.head(next) * width);
            if let Some(home) = visit {
                if me == home {
                    let head = blocks[next].head.as_ref().expect("own head");
                    let (tag, token) = tags.next_send(f, home, owner);
                    send(f, chain, owner, tag, head, &[&token], Clone::clone);
                } else if me == owner {
                    let head = blocks[next].head.as_ref().expect("visiting head");
                    let (tag, token) = tags.next_recv(f, home, owner);
                    receive(
                        f,
                        chain,
                        home,
                        tag,
                        head_len,
                        head,
                        &[&token],
                        |data, head| {
                            *head = data;
                        },
                    );
                }
            }
            if me == owner {
                let reflector = state
                    .get_or_insert_with(|| f.register(Reflector::new(band)))
                    .clone();
                let mut pieces: Pieces<T> = Vec::new();
                let own = &blocks[block];
                if let Some(head) = &own.head {
                    pieces.push((layout.start(block), head.clone()));
                }
                pieces.push((
                    layout.start(block) + layout.head(block),
                    own.body.clone().expect("own block"),
                ));
                if reaches {
                    let piece = if layout.head(next) > 0 {
                        &blocks[next].head
                    } else {
                        &blocks[next].body
                    };
                    pieces.push((layout.start(next), piece.clone().expect("next block")));
                }
                let stored: Data<Vec<T>> = f.register(Vec::new());
                if !layout.chunk_steps(sweep, block).is_empty() {
                    chunks.insert((sweep, block), stored.clone());
                }
                let mut accesses: Vec<_> = pieces.iter().map(|(_, p)| p.write()).collect();
                accesses.push(reflector.write());
                accesses.push(stored.write());
                let (held, carried, out) = (pieces.clone(), reflector.clone(), stored.clone());
                f.task(Priority::Normal, &accesses, move |ctx| {
                    let mut guards: Vec<_> = held.iter().map(|(_, p)| ctx.write(p)).collect();
                    let mut pieces: Vec<(usize, &mut Vec<T>)> = held
                        .iter()
                        .zip(&mut guards)
                        .map(|((first, _), guard)| (*first, &mut **guard))
                        .collect();
                    chase(
                        layout,
                        sweep,
                        block,
                        &mut pieces,
                        &mut ctx.write(&carried),
                        &mut ctx.write(&out),
                    );
                });
            }
            if let Some(home) = visit {
                if me == owner {
                    let head = blocks[next].head.as_ref().expect("visiting head");
                    let (tag, token) = tags.next_send(f, owner, home);
                    send(f, chain, home, tag, head, &[&token], Clone::clone);
                } else if me == home {
                    let head = blocks[next].head.as_ref().expect("own head");
                    let (tag, token) = tags.next_recv(f, owner, home);
                    receive(
                        f,
                        chain,
                        owner,
                        tag,
                        head_len,
                        head,
                        &[&token],
                        |data, head| {
                            *head = data;
                        },
                    );
                }
            }
            if let Some(to) = onward {
                if me == owner {
                    let reflector = state.as_ref().expect("reflector of this chunk");
                    let (tag, token) = tags.next_send(f, owner, to);
                    send(
                        f,
                        chain,
                        to,
                        tag,
                        reflector,
                        &[&tokens[block], &token],
                        |r| [r.tau].into_iter().chain(r.v.iter().copied()).collect(),
                    );
                } else if me == to {
                    let reflector = state
                        .get_or_insert_with(|| f.register(Reflector::new(band)))
                        .clone();
                    let (tag, token) = tags.next_recv(f, owner, to);
                    receive(
                        f,
                        chain,
                        owner,
                        tag,
                        band + 1,
                        &reflector,
                        &[&tokens[block], &token],
                        |data: Vec<T>, r| {
                            r.tau = data[0];
                            r.v.copy_from_slice(&data[1..]);
                        },
                    );
                }
            }
        }
    }

    // Gather d and e: each rank contributes the columns it owns.
    let tridiagonal = f.register(tridiagonal);
    {
        let pieces: Pieces<T> = blocks
            .iter()
            .enumerate()
            .filter(|&(block, _)| layout.owner(block) == me)
            .flat_map(|(block, b)| {
                let head = b.head.clone().map(|h| (layout.start(block), h));
                let body = b.body.clone().map(|p| {
                    let first = layout.start(block) + layout.head(block);
                    (first, p)
                });
                head.into_iter().chain(body)
            })
            .collect();
        let mut accesses: Vec<_> = pieces.iter().map(|(_, p)| p.read()).collect();
        accesses.push(tridiagonal.write());
        let (held, out) = (pieces.clone(), tridiagonal.clone());
        f.task(Priority::Normal, &accesses, move |ctx| {
            let mut out = ctx.write(&out);
            for (first, piece) in &held {
                for (j, column) in (*first..).zip(ctx.read(piece).chunks_exact(width)) {
                    out[j] = column[0].real_part();
                    if j + 1 < n {
                        out[n + j] = column[1].real_part();
                    }
                }
            }
        });
    }
    if ranks > 1 {
        let (input, output) = (tridiagonal.clone(), tridiagonal.clone());
        f.comm(
            reduce_chain,
            Use::Exclusive,
            &[tridiagonal.write()],
            move |comm, ctx| comm.all_reduce(SystemOperation::sum(), ctx.read(&input).to_vec()),
            move |request, ctx| ctx.write(&output).copy_from_slice(&request.into_buffer()),
        );
    }

    // Each reflector to the rank which stores it, one message per pair.
    let incoming: Vec<Data<&mut Vec<T>>> = incoming.iter_mut().map(|v| f.register(v)).collect();
    for to in 0..ranks {
        let list: Vec<(usize, usize)> = layout.reflectors(dist, cols, me, to).collect();
        if list.is_empty() {
            continue;
        }
        let mut sources: Vec<Data<Vec<T>>> = Vec::new();
        // Where each reflector lies: (source, offset).
        let mut places = Vec::with_capacity(list.len());
        let mut seen = HashMap::new();
        for (sweep, k) in list {
            let block = layout.step_col(sweep, k) / layout.chunk;
            let source = *seen.entry((sweep, block)).or_insert_with(|| {
                sources.push(chunks[&(sweep, block)].clone());
                sources.len() - 1
            });
            places.push((source, (k - layout.chunk_steps(sweep, block).start) * band));
        }
        let message: Data<Vec<T>> = f.register(Vec::new());
        let mut accesses: Vec<_> = sources.iter().map(Data::read).collect();
        accesses.push(if to == me {
            incoming[me].write()
        } else {
            message.write()
        });
        let target = (to != me).then(|| message.clone());
        let (held, own) = (sources.clone(), incoming[me].clone());
        f.task(Priority::Normal, &accesses, move |ctx| {
            let guards: Vec<_> = held.iter().map(|s| ctx.read(s)).collect();
            let data = places
                .iter()
                .flat_map(|&(source, at)| guards[source][at..at + band].iter().copied());
            match target {
                Some(message) => ctx.write(&message).extend(data),
                None => ctx.write(&own).extend(data),
            }
        });
        if to != me {
            let (tag, token) = tags.next_send(f, me, to);
            send(f, chain, to, tag, &message, &[&token], Clone::clone);
        }
    }
    for from in (0..ranks).filter(|&from| from != me) {
        let len = layout.reflectors(dist, cols, from, me).count() * band;
        if len > 0 {
            let (tag, token) = tags.next_recv(f, from, me);
            receive(
                f,
                chain,
                from,
                tag,
                len,
                &incoming[from],
                &[&token],
                |data, incoming: &mut &mut Vec<T>| **incoming = data,
            );
        }
    }
}
