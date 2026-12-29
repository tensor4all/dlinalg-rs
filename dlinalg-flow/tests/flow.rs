//! End-to-end tests on the caller's threadteam executor.

use dlinalg_flow::{Data, Flow, Options, Priority, run};
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use threadteam::{Exec, Pool};

// Join only after the body reports completion, so a stuck executor cannot block libtest.
fn with_timeout(test: fn()) {
    let (finished, result) = mpsc::channel();
    let handle = thread::spawn(move || {
        let _ = finished.send(catch_unwind(test));
    });
    let outcome = result
        .recv_timeout(Duration::from_secs(10))
        .expect("integration test did not finish within 10 seconds");
    handle.join().unwrap();
    if let Err(payload) = outcome {
        resume_unwind(payload);
    }
}

const TILES: usize = 16;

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

fn program(exec: &mut Exec<'_>, seed: u32, serial: bool) -> ([u32; TILES], dlinalg_flow::Stats) {
    let mut result = [0; TILES];
    let stats = run(
        exec,
        Options {
            serial,
            live_limit: NonZeroUsize::new(3),
            ..Options::default()
        },
        |f| {
            // Put the live tiles above the first byte of the scheduler's datum IDs.
            for _ in 0..256 {
                f.register(());
            }
            let data: [_; TILES] = std::array::from_fn(|i| {
                f.register(seed.rotate_left(i as u32) ^ (0x8000_0000 | i as u32))
            });
            let mut random = seed;
            for _ in 0..16 {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = &data[(random >> 16) as usize % TILES];
                let y = &data[(random >> 28) as usize % TILES];
                let (input, output) = (x.clone(), y.clone());
                // Low LCG bits cycle predictably, so use high bits for the task kind.
                match (random >> 24) & 3 {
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

macro_rules! timed_tests {
    ($($test:ident),+ $(,)?) => {
        mod timed {
            $(#[test]
            fn $test() {
                super::with_timeout(super::$test);
            })+
        }
    };
}

timed_tests!(
    borrowed_seeded_programs_match_serial,
    nested_scope_cannot_escalate,
    task_panic_joins_and_preserves_the_payload,
    expansion_panic_stops_later_worker_task_and_preserves_payload,
    caught_expansion_unwind_still_cancels_run,
    coordinator_tasks_use_the_coordinator,
    coordinator_tasks_never_join_gangs,
);

fn borrowed_seeded_programs_match_serial() {
    let pool = test_pool(5);
    for width in 2..=5 {
        let mut exec = Exec::new(&pool, width).unwrap();
        for (seed, tasks, expansions) in [(7, 13, 6), (0x9876_5432, 19, 9), (0xffff_fffb, 12, 13)] {
            let (serial, serial_stats) = program(&mut exec, seed, true);
            let (parallel, stats) = program(&mut exec, seed, false);
            assert_eq!(parallel, serial);
            assert_eq!(
                (serial_stats.tasks, serial_stats.expansions),
                (tasks, expansions)
            );
            assert_eq!((stats.tasks, stats.expansions), (tasks, expansions));
            assert_eq!(stats.participants, width);
            assert!(!stats.team_refused);
            assert!((1..=3).contains(&stats.peak_outer));
        }
    }
}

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

fn task_panic_joins_and_preserves_the_payload() {
    let pool = test_pool(2);
    let mut exec = Exec::new(&pool, 2).unwrap();
    let followed = AtomicBool::new(false);
    let coordinator = thread::current().id();
    let (release, released) = mpsc::channel();
    let (started, start) = mpsc::channel();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let followed = &followed;
        run(&mut exec, Options::default(), move |f| {
            let x = f.register(0);
            f.task(Priority::Normal, &[x.write()], move |_| {
                assert_ne!(thread::current().id(), coordinator);
                started.send(()).unwrap();
                released.recv_timeout(Duration::from_secs(5)).unwrap();
                resume_unwind(Box::new(17u32))
            });
            f.task(Priority::High, &[x.read()], move |_| {
                followed.store(true, Relaxed)
            });
            start.recv_timeout(Duration::from_secs(5)).unwrap();
            release.send(()).unwrap();
        });
    }))
    .unwrap_err();
    assert_eq!(panic.downcast_ref::<u32>(), Some(&17));
    assert!(!followed.load(Relaxed));
    assert_eq!(run(&mut exec, Options::default(), |_| {}).participants, 2);
}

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

fn caught_expansion_unwind_still_cancels_run() {
    for serial in [true, false] {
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

        assert!(caught);
        assert_eq!(panic.unwrap_err().downcast_ref::<u32>(), Some(&29));
    }
}

fn coordinator_tasks_use_the_coordinator() {
    for multi_rank in [false, true] {
        for coordinator_tasks in [false, true] {
            let pool = test_pool(2);
            let mut exec = Exec::new(&pool, 2).unwrap();
            let coordinator = thread::current().id();
            let ran_on_coordinator = AtomicBool::new(false);
            let (started, start) = mpsc::channel();
            let (release, released) = mpsc::channel::<()>();
            let ran = &ran_on_coordinator;
            let stats = run(
                &mut exec,
                Options {
                    multi_rank,
                    coordinator_tasks,
                    ..Options::default()
                },
                move |f| {
                    let x = f.register(0_u32);
                    f.task(Priority::Normal, &[], move |_| {
                        started.send(()).unwrap();
                        if coordinator_tasks {
                            released.recv().unwrap();
                        } else {
                            let _ = released.recv_timeout(Duration::from_millis(200));
                        }
                    });
                    start.recv_timeout(Duration::from_secs(5)).unwrap();
                    let out = x.clone();
                    f.task(Priority::Normal, &[x.write()], move |ctx| {
                        if thread::current().id() == coordinator {
                            ran.store(true, Relaxed);
                        }
                        *ctx.write(&out) += 1;
                    });
                    // With a dedicated coordinator the worker finishes the blocker
                    // first; with coordinator tasks the coordinator runs it at once.
                    assert_eq!(*f.wait(&x), 1);
                    let _ = release.send(());
                },
            );
            assert_eq!(
                ran_on_coordinator.load(Relaxed),
                coordinator_tasks,
                "multi_rank={multi_rank} coordinator_tasks={coordinator_tasks}"
            );
            assert_eq!(stats.tasks, 2);
        }
    }
}

fn coordinator_tasks_never_join_gangs() {
    let pool = test_pool(3);
    let mut exec = Exec::new(&pool, 3).unwrap();
    let coordinator = thread::current().id();
    let on_coordinator = AtomicBool::new(false);
    let on_worker = AtomicBool::new(false);
    let flag = &on_coordinator;
    let worker = &on_worker;
    run(
        &mut exec,
        Options {
            multi_rank: true,
            coordinator_tasks: true,
            ..Options::default()
        },
        move |f| {
            let x = f.register(0_u32);
            let value = x.clone();
            f.gang(
                &[x.write()],
                |_| 2,
                move |member| {
                    if thread::current().id() == coordinator {
                        flag.store(true, Relaxed);
                    } else {
                        worker.store(true, Relaxed);
                    }
                    if member.index() == 0 {
                        *member.write(&value) = 1;
                    }
                },
            );
            assert_eq!(*f.wait(&x), 1);
        },
    );
    assert!(!on_coordinator.load(Relaxed));
    assert!(on_worker.load(Relaxed));
}
