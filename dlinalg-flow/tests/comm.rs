//! Ordering rules of chains and gangs, progress, and the error paths.

mod common;

use common::{After, When, test_pool, timed};
use dlinalg_flow::{Fatal, Options, Pending, Priority, Use, run};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};
use threadteam::Exec;

fn serial(value: bool) -> Options {
    Options {
        serial: value,
        ..Options::default()
    }
}

/// The order in which two operations on one chain start when the first one's
/// data are produced late.
fn start_order(mode: Use) -> Vec<u32> {
    let pool = test_pool(2);
    let mut exec = Exec::new(&pool, 2).unwrap();
    let order = Mutex::new(Vec::new());
    let overtaken = AtomicBool::new(false);
    run(&mut exec, Options::default(), |f| {
        let chain = f.chain(());
        let slow = f.register(());
        let (overtaken, shared) = (&overtaken, mode == Use::Shared);
        f.task(Priority::Normal, &[slow.write()], move |_| {
            // Shared uses: hold the first operation back until the second has
            // started. Exclusive ones: give the second a chance to overtake.
            if shared {
                while !overtaken.load(SeqCst) {
                    std::thread::yield_now();
                }
            } else {
                sleep(Duration::from_millis(50));
            }
        });
        for (operation, accesses) in [(1, vec![slow.read()]), (2, vec![])] {
            let order = &order;
            f.comm(
                &chain,
                mode,
                &accesses,
                move |_, _| {
                    order.lock().unwrap().push(operation);
                    overtaken.store(true, SeqCst);
                    Ok(After(0))
                },
                |_, _| {},
            );
        }
    });
    order.into_inner().unwrap()
}

#[test]
fn exclusive_uses_start_in_program_order_and_shared_ones_need_not() {
    timed(20, || {
        assert_eq!(start_order(Use::Exclusive), [1, 2]);
        assert_eq!(start_order(Use::Shared), [2, 1]);
    });
}

#[test]
fn a_chain_is_released_when_its_operation_has_started() {
    timed(20, || {
        for is_serial in [true, false] {
            let pool = test_pool(2);
            let mut exec = Exec::new(&pool, 2).unwrap();
            let second = Arc::new(AtomicBool::new(false));
            let stats = run(&mut exec, serial(is_serial), |f| {
                let chain = f.chain(());
                let seen = second.clone();
                // The first completes only after the second has started.
                f.comm(
                    &chain,
                    Use::Exclusive,
                    &[],
                    move |_, _| Ok(When(move || seen.load(SeqCst))),
                    |_, _| {},
                );
                let second = second.clone();
                f.comm(
                    &chain,
                    Use::Exclusive,
                    &[],
                    move |_, _| {
                        second.store(true, SeqCst);
                        Ok(After(3))
                    },
                    |_, _| {},
                );
            });
            assert_eq!(stats.comms, 2);
        }
    });
}

/// A gang's operation that completes only after another operation has finished.
/// The coordinator must keep progressing that one while the gang waits.
fn gang_waits_for(is_serial: bool, other_first: bool) {
    let pool = test_pool(3);
    let mut exec = Exec::new(&pool, 3).unwrap();
    let finished = Arc::new(AtomicBool::new(false));
    let stats = run(&mut exec, serial(is_serial), |f| {
        let (gang_chain, other_chain) = (f.chain(()), f.chain(()));
        let other = |f: &mut dlinalg_flow::Flow<'_, '_>| {
            let finished = finished.clone();
            f.comm(
                &other_chain,
                Use::Exclusive,
                &[],
                |_, _| Ok(After(20)),
                move |_, _| finished.store(true, SeqCst),
            );
        };
        if other_first {
            other(f);
        }
        let chain = gang_chain.clone();
        let seen = finished.clone();
        f.gang(
            &[gang_chain.exclusive()],
            |_| 2,
            move |member| {
                if member.index() == 0 {
                    let seen = seen.clone();
                    let reply =
                        member.comm(&chain, move |_| Ok(When(move || seen.load(SeqCst))), |_| 7);
                    assert_eq!(reply, Ok(7));
                }
                assert_eq!(member.barrier(), Ok(()));
            },
        );
        if !other_first {
            other(f);
        }
    });
    assert_eq!((stats.comms, stats.gangs), (1, 1));
}

#[test]
fn other_communication_progresses_while_a_gang_waits() {
    timed(20, || {
        gang_waits_for(false, false);
        gang_waits_for(false, true);
        gang_waits_for(true, true);
    });
}

#[test]
fn a_gang_taking_every_worker_waits_for_earlier_tasks() {
    timed(20, || {
        let pool = test_pool(3);
        let mut exec = Exec::new(&pool, 3).unwrap();
        let done = AtomicBool::new(false);
        let members = AtomicUsize::new(0);
        run(&mut exec, Options::default(), |f| {
            f.task(Priority::Normal, &[], |_| {
                sleep(Duration::from_millis(50));
                done.store(true, SeqCst);
            });
            let (done, members) = (&done, &members);
            // Asks for more than there are.
            f.gang(
                &[],
                |_| 9,
                move |member| {
                    assert_eq!(member.width(), 2);
                    assert!(done.load(SeqCst), "started before an earlier task ended");
                    members.fetch_add(1, SeqCst);
                },
            );
        });
        assert_eq!(members.load(SeqCst), 2);
    });
}

#[test]
fn a_gang_leaving_a_worker_free_overlaps_earlier_tasks() {
    timed(20, || {
        let pool = test_pool(4);
        let mut exec = Exec::new(&pool, 4).unwrap();
        let in_gang = AtomicBool::new(false);
        run(&mut exec, Options::default(), |f| {
            // Ends only when the later gang runs beside it.
            f.task(Priority::Normal, &[], |_| {
                while !in_gang.load(SeqCst) {
                    std::thread::yield_now();
                }
            });
            let in_gang = &in_gang;
            f.gang(&[], |_| 2, move |_| in_gang.store(true, SeqCst));
        });
    });
}

#[test]
fn gangs_run_one_at_a_time_in_program_order() {
    timed(20, || {
        let pool = test_pool(4);
        let mut exec = Exec::new(&pool, 4).unwrap();
        let order = Mutex::new(Vec::new());
        run(&mut exec, Options::default(), |f| {
            let slow = f.register(());
            f.task(Priority::Normal, &[slow.write()], |_| {
                sleep(Duration::from_millis(50))
            });
            // The second gang's data are free long before the first's.
            for (gang, accesses) in [(1, vec![slow.read()]), (2, vec![])] {
                let order = &order;
                f.gang(&accesses, |_| 1, move |_| order.lock().unwrap().push(gang));
            }
        });
        assert_eq!(order.into_inner().unwrap(), [1, 2]);
    });
}

#[test]
fn gang_width_reads_the_declared_input() {
    timed(20, || {
        let pool = test_pool(5);
        let mut exec = Exec::new(&pool, 5).unwrap();
        let members = AtomicUsize::new(0);
        run(&mut exec, Options::default(), |f| {
            let n = f.register(0);
            let out = n.clone();
            f.task(Priority::Normal, &[n.write()], move |ctx| {
                *ctx.write(&out) = 3
            });
            let (width, members) = (n.clone(), &members);
            f.gang(
                &[n.read()],
                move |ctx| *ctx.read(&width),
                move |_| {
                    members.fetch_add(1, SeqCst);
                },
            );
        });
        assert_eq!(members.load(SeqCst), 3);
    });
}

/// A handle may outlive its run. It does not own the communicator, which the
/// coordinator drops, so dropping the last handle on another thread is safe.
#[test]
fn an_escaped_chain_can_be_dropped_on_another_thread() {
    timed(20, || {
        for is_serial in [true, false] {
            let pool = test_pool(2);
            let mut exec = Exec::new(&pool, 2).unwrap();
            // `Rc` is not `Send`: it may only be dropped on the coordinator.
            let communicator = Rc::new(());
            let mut escaped = None;
            run(&mut exec, serial(is_serial), |f| {
                let chain = f.chain(communicator.clone());
                f.comm(&chain, Use::Exclusive, &[], |_, _| Ok(After(3)), |_, _| {});
                let member = chain.clone();
                f.gang(
                    &[chain.exclusive()],
                    |_| 1,
                    move |gang| {
                        assert_eq!(gang.comm(&member, |_| Ok(After(0)), |_| ()), Ok(()));
                    },
                );
                escaped = Some(chain);
            });
            // The run dropped the communicator although a handle is left.
            assert_eq!(Rc::strong_count(&communicator), 1);
            let chain = escaped.expect("the submission ran");
            std::thread::spawn(move || drop(chain)).join().unwrap();
        }
    });
}

fn expect_panic(body: impl FnOnce()) -> Box<dyn std::any::Any + Send> {
    catch_unwind(AssertUnwindSafe(body)).unwrap_err()
}

#[test]
fn rejected_submissions() {
    timed(20, || {
        let text = |panic: Box<dyn std::any::Any + Send>| {
            (*panic.downcast_ref::<&str>().expect("a message")).to_owned()
        };
        let run_serial = |submit: fn(&mut dlinalg_flow::Flow<'_, 'static>)| {
            text(expect_panic(|| {
                run(&mut Exec::serial(), Options::default(), submit);
            }))
        };
        assert_eq!(
            run_serial(|f| f.expand(&[], &[], |f, _| f.gang(&[], |_| 1, |_| {}))),
            "gang is only available in outer submission"
        );
        assert_eq!(
            run_serial(|f| {
                let chain = f.chain(());
                f.gang(&[chain.shared()], |_| 1, |_| {});
            }),
            "a gang holds its chains exclusively"
        );
        assert_eq!(
            run_serial(|f| {
                let chain = f.chain(());
                f.task(Priority::Normal, &[chain.exclusive()], |_| {});
            }),
            "chain not allowed here"
        );
        assert_eq!(
            run_serial(|f| {
                let chain = f.chain(());
                let child = chain.clone();
                f.expand(&[], &[chain.shared()], move |f, _| {
                    f.comm(&child, Use::Exclusive, &[], |_, _| Ok(After(0)), |_, _| {});
                });
            }),
            "access outside expansion scope"
        );
    });
}

#[test]
fn caught_inline_gang_unwind_still_cancels_run() {
    timed(10, || {
        let panic = expect_panic(|| {
            run(&mut Exec::serial(), Options::default(), |f| {
                let _ = expect_panic(|| {
                    f.gang(
                        &[],
                        |_| 1,
                        |_| resume_unwind(Box::new("inline gang failed")),
                    );
                });
                // A later failure cannot replace a failure that already cancelled the run.
                resume_unwind(Box::new("submission failed later"));
            });
        });
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"inline gang failed"));
    });
}

struct PanickingPoll;

impl Pending for PanickingPoll {
    fn poll(&mut self) -> Result<bool, Fatal> {
        resume_unwind(Box::new("inline poll failed"))
    }
}

impl Drop for PanickingPoll {
    fn drop(&mut self) {
        println!("inline pending dropped");
    }
}

struct Broken;

impl Pending for Broken {
    fn poll(&mut self) -> Result<bool, Fatal> {
        Err(Fatal::new("lost rank"))
    }
}

#[derive(Clone, Copy, Debug)]
enum Failure {
    Operation,
    Request,
    Task,
    Member,
}

const FAILURES: [Failure; 4] = [
    Failure::Operation,
    Failure::Request,
    Failure::Task,
    Failure::Member,
];

/// A run in which one thing fails while a gang waits at its barrier and, where
/// the failure is not the request itself, for an operation that never completes.
fn fail(failure: Failure, options: Options) {
    let pool = test_pool(4);
    let mut exec = Exec::new(&pool, 4).unwrap();
    run(&mut exec, options, |f| {
        let (first, second) = (f.chain(()), f.chain(()));
        let waiting = Arc::new(AtomicBool::new(false));
        let chain = first.clone();
        let entered = waiting.clone();
        f.gang(
            &[first.exclusive()],
            |_| 2,
            move |member| {
                if member.index() == 0 {
                    let entered = entered.clone();
                    let reply = member.comm(
                        &chain,
                        move |_| {
                            entered.store(true, SeqCst);
                            Ok(When(move || false))
                        },
                        |_| (),
                    );
                    assert!(reply.is_err(), "nothing completes this");
                    return;
                }
                if matches!(failure, Failure::Member) {
                    while !entered.load(SeqCst) {
                        std::thread::yield_now();
                    }
                    resume_unwind(Box::new("member failed"));
                }
                let _ = member.barrier();
            },
        );
        match failure {
            Failure::Operation => {
                f.comm(&second, Use::Exclusive, &[], |_, _| Ok(Broken), |_, _| {})
            }
            Failure::Request => f.comm(
                &second,
                Use::Exclusive,
                &[],
                |_, _| Err::<After, _>(Fatal::new("cannot start")),
                |_, _| {},
            ),
            Failure::Task => f.task(Priority::Normal, &[], |_| {
                resume_unwind(Box::new("task failed"))
            }),
            Failure::Member => {}
        }
    });
}

#[test]
fn with_one_rank_a_failure_releases_everything_and_is_resumed() {
    timed(30, || {
        for failure in FAILURES {
            let panic = expect_panic(|| fail(failure, Options::default()));
            match failure {
                Failure::Operation => {
                    assert_eq!(panic.downcast_ref(), Some(&Fatal::new("lost rank")));
                }
                Failure::Request => {
                    assert_eq!(panic.downcast_ref(), Some(&Fatal::new("cannot start")));
                }
                Failure::Task => {
                    assert_eq!(panic.downcast_ref::<&str>(), Some(&"task failed"));
                }
                Failure::Member => {
                    assert_eq!(panic.downcast_ref::<&str>(), Some(&"member failed"));
                }
            }
        }
    });
}

fn report_and_exit(message: &str) -> ! {
    println!("on_fatal: {message}");
    std::process::exit(42)
}

const CHILD: &str = "DLINALG_FLOW_FATAL_CASE";

/// `on_fatal` must not return, so each case runs in its own process.
#[test]
fn with_several_ranks_a_failure_calls_on_fatal() {
    if let Ok(case) = std::env::var(CHILD) {
        let options = Options {
            multi_rank: true,
            on_fatal: Some(report_and_exit),
            ..Options::default()
        };
        let case = case.parse::<usize>().unwrap();
        if case == FAILURES.len() {
            run(&mut Exec::serial(), options, |f| {
                let chain = f.chain(());
                let member_chain = chain.clone();
                f.gang(
                    &[chain.exclusive()],
                    |_| 1,
                    move |member| {
                        let _ = member.comm(&member_chain, |_| Ok(PanickingPoll), |_| ());
                    },
                );
            });
        } else {
            fail(FAILURES[case], options);
        }
        std::process::exit(1);
    }
    // Leave time for the parent to kill and reap a child before the outer timeout.
    timed(60, || {
        for (case, expected) in [
            "lost rank",
            "cannot start",
            "task failed",
            "member failed",
            "inline poll failed",
        ]
        .into_iter()
        .enumerate()
        {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "with_several_ranks_a_failure_calls_on_fatal",
                    "--nocapture",
                ])
                .env(CHILD, case.to_string())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while child.try_wait().unwrap().is_none() {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    child.wait().unwrap();
                    panic!("case {case} did not end");
                }
                sleep(Duration::from_millis(10));
            }
            let output = child.wait_with_output().unwrap();
            let text = String::from_utf8_lossy(&output.stdout);
            assert_eq!(output.status.code(), Some(42), "case {case}: {text}");
            assert!(text.contains(expected), "case {case}: {text}");
            assert!(!text.contains("inline pending dropped"), "{text}");
        }
    });
}
