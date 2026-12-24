use super::*;
use crate::coordinator::coordinate;
use crate::graph::Mode;
use crate::{Options, Priority};
use loom::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

/// Stack of a model thread, in bytes. Loom's default (32 KiB) is too small for
/// the unwinding paths of an unoptimised build on macOS arm64.
const STACK_BYTES: usize = 1 << 16;

fn spawn(body: impl FnOnce() + Send + 'static) -> loom::thread::JoinHandle<()> {
    loom::thread::Builder::new()
        .stack_size(STACK_BYTES)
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
fn cancel_then_close_preserves_payload_and_wakes_worker() {
    check(loom::model::Builder::new(), || {
        let scheduler = loom::sync::Arc::new(Scheduler::new(&Options::default()));
        let worker = {
            let scheduler = scheduler.clone();
            spawn(move || scheduler.work(&Arc::new(())))
        };
        scheduler.cancel(Box::new(23u32));
        // Closing also wakes workers; join first to test the cancellation wakeup.
        worker.join().unwrap();
        scheduler.close();
        let scheduler = loom::sync::Arc::try_unwrap(scheduler).ok().unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| scheduler.finish(false))).unwrap_err();
        assert_eq!(panic.downcast_ref::<u32>(), Some(&23));
    });
}

#[test]
fn panic_closes_claims_and_wakes_waiters() {
    check(loom::model::Builder::new(), || {
        let scheduler = loom::sync::Arc::new(Scheduler::new(&Options::default()));
        let owner = Arc::new(());
        // A ready coordinator-only reservation must not prevent workers from
        // claiming the independent task behind it, even in the higher lane.
        scheduler.insert(
            None,
            Accesses::new(),
            vec![],
            Kind::Expansion,
            Job::Coordinator,
        );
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
        assert!(
            matches!(
                scheduler
                    .state
                    .lock()
                    .unwrap()
                    .graph
                    .claim(&[Kind::Expansion]),
                Some((_, Job::Coordinator))
            ),
            "workers must leave the coordinator-only expansion unclaimed"
        );
        let scheduler = loom::sync::Arc::try_unwrap(scheduler).ok().unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| scheduler.finish(false))).unwrap_err();
        assert_eq!(panic.downcast_ref::<u32>(), Some(&17));
    });
}

/// Rule G4: no lane of a gang is taken while fewer workers are free than it
/// needs, and once one is taken the others are reserved for it.
#[test]
fn the_lanes_of_a_gang_are_reserved_together() {
    check(loom::model::Builder::new(), || {
        let scheduler = Scheduler::new(&Options::default());
        let owner = Arc::new(());
        // Three workers, all played by this thread.
        scheduler.set_width(4);
        let task = || {
            scheduler.insert(
                None,
                Accesses::new(),
                Vec::new(),
                Kind::Normal,
                Job::Normal {
                    accesses: Accesses::new(),
                    task: Box::new(|_| ()),
                },
            )
        };
        let claim = || match scheduler.next() {
            Some(Work::Task(id, accesses, task)) => Ok((id, accesses, task)),
            Some(Work::Gang { index, .. }) => Err(index),
            None => panic!("there is work"),
        };
        let finish = |(id, accesses, job): (Id, Accesses, Compute<'static>)| {
            scheduler.compute(id, &owner, accesses, job, true)
        };
        task();
        task();
        let (first, second) = (claim().unwrap(), claim().unwrap());
        scheduler.lock().gang = Some(Launched {
            id: 0,
            body: Arc::new(|_: &Member<'_, 'static>| ()),
            accesses: Arc::default(),
            width: 2,
            joined: 0,
            left: 0,
            barrier: Arc::new(Barrier::new(2)),
        });
        // One worker is free and the gang needs two: it takes a task instead.
        task();
        let third = claim().expect("no lane may be taken alone");
        finish(first);
        finish(second);
        // Two are free: the first lane reserves the second, although a task is
        // ready before the second worker arrives.
        task();
        assert_eq!(claim().err(), Some(0));
        assert_eq!(claim().err(), Some(1));
        finish(third);
        finish(claim().expect("the third worker still computes"));
    });
}
