//! Speed of the chunked task graph against a sequential run and against one
//! thread per sweep, on one rank (issue #10).
//!
//! Run with pinned cores, for example:
//!
//! ```sh
//! taskset -c 0-3 env DLINALG_B2T_N=8192 DLINALG_B2T_THREADS=4 \
//!   DLINALG_B2T_BANDS=16,32,64,128 \
//!   cargo bench --locked -p dlinalg --features mpi --bench band_to_tridiag
//! ```
//!
//! `DLINALG_B2T_N`, `DLINALG_B2T_BANDS` (comma separated) and
//! `DLINALG_B2T_THREADS` change the order, band widths and thread count.

use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use dlinalg::{
    Axis, BulgeBlocks, Distribution, MatrixMut, Real, TridiagScalar, band_to_tridiagonal, mpi::Grid,
};
use dlinalg_flow::Options;
use mpi::environment::Threading;
use threadteam::{Exec, Pool};

#[path = "../src/band_to_tridiag/kernels.rs"]
mod kernels;

use kernels::{Reflector, Work, step};

fn entry(i: usize, j: usize) -> f64 {
    let x = (i as u64 * 1009 + j as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (x >> 40) as f64 / (1u64 << 24) as f64 - 0.5
}

fn sweeps_real(n: usize) -> usize {
    n.saturating_sub(2)
}

fn steps_of(n: usize, band: usize, sweep: usize) -> usize {
    if band == 1 || sweep + 2 == n {
        1
    } else {
        (n - sweep - 2).div_ceil(band)
    }
}

/// One thread per sweep at a time, waiting on the progress of the sweep before
/// it, as DLA-Future does. The band is shared under one lock per block of
/// `band` columns, which a step takes in order. Returns the diagonal.
fn thread_per_sweep(n: usize, band: usize, threads: usize) -> Vec<f64> {
    let width = 2 * band;
    let num_blocks = n.div_ceil(band);
    let blocks: Vec<Mutex<Vec<f64>>> = (0..num_blocks)
        .map(|block| {
            let start = block * band;
            let len = band.min(n - start);
            let mut data = vec![0.0; len * width];
            for (j, column) in (start..).zip(data.chunks_exact_mut(width)) {
                for (i, x) in (j..n.min(j + band + 1)).zip(column) {
                    *x = entry(i, j);
                }
            }
            Mutex::new(data)
        })
        .collect();
    let sweeps = sweeps_real(n);
    let done: Vec<AtomicUsize> = (0..sweeps).map(|_| AtomicUsize::new(0)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut reflector = Reflector::<f64>::new(band);
                let mut work = Work::new(band);
                let mut scratch = Vec::new();
                loop {
                    let sweep = next.fetch_add(1, Ordering::Relaxed);
                    if sweep >= sweeps {
                        break;
                    }
                    let wait = |steps: usize| {
                        if sweep == 0 {
                            return;
                        }
                        let steps = steps.min(steps_of(n, band, sweep - 1));
                        let mut spins = 0u32;
                        while done[sweep - 1].load(Ordering::Acquire) < steps {
                            spins += 1;
                            if spins < 1000 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                    };
                    wait(1);
                    {
                        let mut block = blocks[sweep / band].lock().unwrap();
                        let at = sweep % band * width;
                        reflector.start(&mut block[at..at + width], band.min(n - sweep - 1));
                    }
                    for k in 0..steps_of(n, band, sweep) {
                        wait(k + 2);
                        let j = sweep + 1 + k * band;
                        let len = band.min(n - j);
                        let below = band.min(n.saturating_sub(band + j));
                        let block = j / band;
                        let at = (j - block * band) * width;
                        let mut first = blocks[block].lock().unwrap();
                        // A copy is cheaper here than split kernels, since
                        // almost every step lies across two of these blocks.
                        if at + len * width <= first.len() {
                            let window = &mut first[at..at + len * width];
                            let tail = &mut [];
                            step(
                                window,
                                tail,
                                len,
                                band,
                                len,
                                below,
                                &mut reflector,
                                &mut work,
                            );
                        } else {
                            let mut second = blocks[block + 1].lock().unwrap();
                            let split = first.len() - at;
                            scratch.clear();
                            scratch.extend_from_slice(&first[at..]);
                            scratch.extend_from_slice(&second[..len * width - split]);
                            let tail = &mut [];
                            step(
                                &mut scratch,
                                tail,
                                len,
                                band,
                                len,
                                below,
                                &mut reflector,
                                &mut work,
                            );
                            first[at..].copy_from_slice(&scratch[..split]);
                            second[..len * width - split].copy_from_slice(&scratch[split..]);
                        }
                        drop(first);
                        done[sweep].store(k + 1, Ordering::Release);
                    }
                }
            });
        }
    });
    blocks
        .iter()
        .flat_map(|block| {
            let data = block.lock().unwrap();
            data.chunks_exact(width).map(|c| c[0]).collect::<Vec<_>>()
        })
        .collect()
}

fn best(mut run: impl FnMut() -> Vec<f64>) -> (Duration, Vec<f64>) {
    let mut best = Duration::MAX;
    let mut result = Vec::new();
    for _ in 0..3 {
        let start = Instant::now();
        result = run();
        best = best.min(start.elapsed());
    }
    (best, result)
}

/// Block widths split steps differently, which changes the rounding.
fn close(a: &[f64], b: &[f64]) {
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() < 1e-6, "{a} {b}");
    }
}

fn main() {
    let number = |name: &str, default: usize| {
        std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
    };
    let n = number("DLINALG_B2T_N", 4096);
    let threads = number("DLINALG_B2T_THREADS", 4);
    let bands: Vec<usize> = std::env::var("DLINALG_B2T_BANDS").map_or_else(
        |_| vec![16, 32, 64, 128],
        |v| v.split(',').map(|b| b.parse().expect("a band")).collect(),
    );
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let grid = Grid::new(&universe, 1, 1).unwrap();
    let pool = Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    for band in bands {
        let axis = Axis::new(n, band, band, 1, 0, 0, 0);
        let dist = Distribution {
            rows: axis,
            cols: axis,
        };
        let mut local = vec![0.0; n * n];
        for j in 0..n {
            for i in j..n.min(j + band + 1) {
                local[i + j * n] = entry(i, j);
            }
        }
        let matrix = MatrixMut::from_scalapack(dist, &mut local, n);
        let tasks = |serial: bool, chunk: usize, budget: usize| {
            let mut exec = Exec::new(&pool, budget).unwrap();
            let options = Options {
                serial,
                ..Options::default()
            };
            let blocks = BulgeBlocks {
                chunk: Some(chunk),
                distributed: None,
            };
            let result =
                band_to_tridiagonal(&mut exec, options, &grid, &matrix, band, blocks).unwrap();
            assert_eq!(result.stats.participants, budget);
            result.diagonal
        };
        println!("f64, n {n}, band {band}, {threads} threads, best of 3 (s)");
        let (time, reference) = best(|| tasks(true, n, 1));
        println!("  sequential, one block       {:.3}", time.as_secs_f64());
        let (time, diagonal) = best(|| thread_per_sweep(n, band, threads));
        println!("  one thread per sweep        {:.3}", time.as_secs_f64());
        close(&diagonal, &reference);
        for factor in [1, 2, 4, 8, 16] {
            let chunk = factor * band;
            // The task graph run inline: its overhead without any contention.
            let (time, inline) = best(|| tasks(true, chunk, 1));
            println!(
                "  inline, block {factor:>2} x band     {:.3}",
                time.as_secs_f64()
            );
            close(&inline, &reference);
            let (time, diagonal) = best(|| tasks(false, chunk, threads));
            println!(
                "  tasks, block {factor:>2} x band      {:.3}",
                time.as_secs_f64()
            );
            assert_eq!(diagonal, inline);
        }
    }
}
