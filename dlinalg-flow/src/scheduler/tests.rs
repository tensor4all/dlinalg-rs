use super::*;
use crate::coordinator::coordinate;
use crate::graph::Mode;
use crate::{Options, Priority};
use loom::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

/// Stack of a model thread, in words. loom's default (32 KiB) is too small for
/// the unwinding paths of an unoptimised build on macOS arm64.
const STACK_WORDS: usize = 1 << 16;

fn spawn(body: impl FnOnce() + Send + 'static) -> loom::thread::JoinHandle<()> {
    loom::thread::Builder::new()
        .stack_size(STACK_WORDS)
        .spawn(body)
        .unwrap()
}

/// `model.check`, with `body` on a thread of its own: loom has no setting for
/// the stack of the model closure itself.
fn check(model: loom::model::Builder, body: fn()) {
    model.check(move || spawn(body).join().unwrap());
}

#[test]
fn readers_and_writer_follow_program_order() {
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(2);
    check(model, || {
        let scheduler = loom::sync::Arc::new(Scheduler::new(&Options::default()));
        let owner = Arc::new(());
        let worker = {
            let (scheduler, owner) = (scheduler.clone(), owner.clone());
            spawn(move || scheduler.work(&owner))
        };
        let reads = loom::sync::Arc::new(AtomicUsize::new(0));
        coordinate(&scheduler, &owner, Options::default(), 2, |f| {
            let x = f.register(0);
            for _ in 0..2 {
                let tile = x.clone();
                let reads = reads.clone();
                f.task(Priority::Normal, &[x.read()], move |ctx| {
                    assert_eq!(*ctx.read(&tile), 0);
                    reads.fetch_add(1, Relaxed);
                });
            }
            let tile = x.clone();
            f.task(Priority::High, &[x.write()], move |ctx| {
                assert_eq!(reads.load(Relaxed), 2);
                *ctx.write(&tile) = 1;
            });
            let tile = x.clone();
            f.task(Priority::High, &[x.read()], move |ctx| {
                assert_eq!(*ctx.read(&tile), 1)
            });
        });
        worker.join().unwrap();
        assert_eq!(
            loom::sync::Arc::try_unwrap(scheduler)
                .ok()
                .unwrap()
                .finish(false)
                .tasks,
            4
        );
    });
}

#[test]
fn panic_closes_claims_and_wakes_waiters() {
    check(loom::model::Builder::new(), || {
        let scheduler = loom::sync::Arc::new(Scheduler::new(&Options::default()));
        let owner = Arc::new(());
        let x_access = Accesses::from([(0, Mode::Write)]);
        scheduler.insert(
            None,
            x_access.clone(),
            Vec::new(),
            Kind::Normal,
            Job::Normal {
                accesses: x_access.clone(),
                task: Box::new(|_| resume_unwind(Box::new(17u32))),
            },
        );
        scheduler.insert(
            None,
            x_access.clone(),
            Vec::new(),
            Kind::High,
            Job::Normal {
                accesses: x_access,
                task: Box::new(|_| panic!("dependent task should not start")),
            },
        );
        let start = || {
            let (scheduler, owner) = (scheduler.clone(), owner.clone());
            spawn(move || scheduler.work(&owner))
        };
        let (worker, peer) = (start(), start());
        worker.join().unwrap();
        peer.join().unwrap();
        let scheduler = loom::sync::Arc::try_unwrap(scheduler).ok().unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| scheduler.finish(false))).unwrap_err();
        assert_eq!(panic.downcast_ref::<u32>(), Some(&17));
    });
}
