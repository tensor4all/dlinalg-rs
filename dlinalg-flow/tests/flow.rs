//! End-to-end tests on the caller's threadteam executor.

use dlinalg_flow::{Data, Flow, Options, Priority, run};
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use threadteam::{Exec, Pool};

fn test_pool(width: usize) -> Pool {
    // The default 2 ms acquisition window can expire on oversubscribed CI runners.
    Pool::builder()
        .threads(width)
        .acquire_timeout(Duration::from_secs(2))
        .build()
        .unwrap()
}

fn plus(f: &mut Flow<'_, '_>, data: &Data<u32>, amount: u32) {
    let out = data.clone();
    f.task(Priority::Normal, &[data.write()], move |ctx| {
        let mut value = ctx.write(&out);
        *value = value.wrapping_add(amount);
    });
}

fn program(exec: &mut Exec<'_>, seed: u32, serial: bool) -> ([u32; 4], dlinalg_flow::Stats) {
    let mut result = [0; 4];
    let stats = run(
        exec,
        Options {
            serial,
            live_limit: NonZeroUsize::new(3),
            ..Options::default()
        },
        |f| {
            let data = [1, 2, 3, 4].map(|x| f.register(x));
            let mut random = seed;
            for _ in 0..16 {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = &data[(random >> 16) as usize % 4];
                let y = &data[(random >> 22) as usize % 4];
                let (input, output) = (x.clone(), y.clone());
                match random % 4 {
                    0 => plus(f, y, random),
                    1 => f.task(Priority::High, &[x.read(), y.write()], move |ctx| {
                        let value = *ctx.read(&input);
                        *ctx.write(&output) = value.wrapping_mul(7);
                    }),
                    2 => f.expand(&[x.read()], &[y.write()], move |f, ctx| {
                        let value = *ctx.read(&input);
                        let out = output.clone();
                        f.expand(&[], &[output.write()], move |f, _| plus(f, &out, value));
                        plus(f, &output, random);
                    }),
                    _ => f.expand(&[], &[y.read()], |_, _| {}),
                }
            }
            for (dst, tile) in result.iter_mut().zip(data.iter()) {
                *dst = *f.wait(tile);
            }
        },
    );
    (result, stats)
}

#[test]
fn borrowed_seeded_programs_match_serial() {
    let pool = test_pool(5);
    for width in 2..=5 {
        let mut exec = Exec::new(&pool, width).unwrap();
        for seed in [7, 24, 42] {
            let (serial, serial_stats) = program(&mut exec, seed, true);
            let (parallel, stats) = program(&mut exec, seed, false);
            assert_eq!(parallel, serial);
            assert_eq!(stats.tasks, 16);
            assert_eq!(stats.expansions, 12);
            assert_eq!(stats.tasks, serial_stats.tasks);
            assert_eq!(stats.participants, width);
            assert!(!stats.team_refused);
            assert!((1..=3).contains(&stats.peak_outer));
        }
    }
}

#[test]
fn nested_scope_cannot_escalate() {
    let panic = catch_unwind(|| {
        run(&mut Exec::serial(), Options::default(), |f| {
            let x = f.register(1);
            let tile = x.clone();
            f.expand(&[], &[x.read()], move |f, _| {
                f.expand(&[], &[tile.write()], |_, _| {});
            });
        });
    })
    .unwrap_err();
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"access outside expansion scope")
    );
}

#[test]
fn task_panic_joins_and_preserves_the_payload() {
    let pool = test_pool(2);
    let mut exec = Exec::new(&pool, 2).unwrap();
    let followed = AtomicBool::new(false);
    let panic = catch_unwind(AssertUnwindSafe(|| {
        run(&mut exec, Options::default(), |f| {
            let x = f.register(0);
            f.task(Priority::Normal, &[x.write()], |_| {
                resume_unwind(Box::new(17u32))
            });
            f.task(Priority::High, &[x.read()], |_| {
                followed.store(true, Relaxed)
            });
        });
    }))
    .unwrap_err();
    assert_eq!(panic.downcast_ref::<u32>(), Some(&17));
    assert!(!followed.load(Relaxed));
    assert_eq!(run(&mut exec, Options::default(), |_| {}).participants, 2);
}

#[test]
fn expansion_panic_stops_later_worker_task_and_preserves_payload() {
    let pool = test_pool(2);
    let mut exec = Exec::new(&pool, 2).unwrap();
    let (started, busy) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let (followed, mut later) = mpsc::channel();
    let mut later_started = false;
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let later = &mut later;
        let later_started = &mut later_started;
        run(&mut exec, Options::default(), move |f| {
            let x = f.register(0);
            f.task(Priority::Normal, &[], move |_| {
                started.send(()).unwrap();
                released.recv_timeout(Duration::from_secs(5)).unwrap();
            });
            busy.recv_timeout(Duration::from_secs(5)).unwrap();
            f.expand(&[], &[x.write()], |_, _| resume_unwind(Box::new(23u32)));
            f.task(Priority::Normal, &[], move |_| followed.send(()).unwrap());

            let unwind = catch_unwind(AssertUnwindSafe(|| drop(f.wait(&x)))).unwrap_err();
            // Keep the coordinator inside submission while the worker tries to claim
            // the queued task, independently of the incomplete expansion.
            release.send(()).unwrap();
            *later_started = later.recv_timeout(Duration::from_millis(200)).is_ok();
            resume_unwind(unwind);
        });
    }))
    .unwrap_err();
    assert_eq!(panic.downcast_ref::<u32>(), Some(&23));
    assert!(
        !later_started && later.try_recv().is_err(),
        "later task started"
    );
}

#[test]
fn caught_expansion_unwind_still_cancels_run() {
    for serial in [true, false] {
        let (finished, result) = mpsc::channel();
        let handle = thread::spawn(move || {
            let pool = test_pool(2);
            let mut exec = Exec::new(&pool, 2).unwrap();
            let mut caught = false;
            let panic = catch_unwind(AssertUnwindSafe(|| {
                run(
                    &mut exec,
                    Options {
                        serial,
                        ..Options::default()
                    },
                    |f| {
                        let x = f.register(0);
                        caught = catch_unwind(AssertUnwindSafe(|| {
                            f.expand(&[], &[x.write()], |_, _| resume_unwind(Box::new(29u32)));
                            drop(f.wait(&x));
                        }))
                        .is_err();
                    },
                );
            }));
            finished.send((caught, panic)).unwrap();
        });
        let (caught, panic) = result
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|err| panic!("run did not report completion (serial={serial}): {err}"));
        handle.join().unwrap();
        assert!(caught);
        assert_eq!(panic.unwrap_err().downcast_ref::<u32>(), Some(&29));
    }
}
