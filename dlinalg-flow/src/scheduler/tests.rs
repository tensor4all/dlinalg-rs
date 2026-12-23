use super::*;
use crate::{Options, Priority, coordinate};
use loom::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

#[test]
fn readers_and_writer_follow_program_order() {
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(2);
    model.check(|| {
        let scheduler = loom::sync::Arc::new(Scheduler::default());
        let owner = Arc::new(());
        let worker = {
            let (scheduler, owner) = (scheduler.clone(), owner.clone());
            loom::thread::spawn(move || scheduler.work(&owner))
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
    loom::model(|| {
        let scheduler = loom::sync::Arc::new(Scheduler::default());
        let worker = {
            let scheduler = scheduler.clone();
            loom::thread::spawn(move || scheduler.work(&Arc::new(())))
        };
        scheduler.cancel(Box::new(23u32));
        scheduler.close();
        worker.join().unwrap();
        let scheduler = loom::sync::Arc::try_unwrap(scheduler).ok().unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| scheduler.finish(false))).unwrap_err();
        assert_eq!(panic.downcast_ref::<u32>(), Some(&23));
    });
}

#[test]
fn panic_closes_claims_and_wakes_waiters() {
    loom::model(|| {
        let scheduler = loom::sync::Arc::new(Scheduler::default());
        let owner = Arc::new(());
        // A ready coordinator-only reservation must not prevent workers from
        // claiming the independent task behind it, even in the higher lane.
        scheduler.insert(
            None,
            Accesses::new(),
            0,
            Job::Expansion {
                inputs: Accesses::new(),
                scope: Accesses::new(),
                expand: Box::new(|_, _| {}),
            },
        );
        let x_access = Accesses::from([(0, crate::Mode::Write)]);
        scheduler.insert(
            None,
            x_access.clone(),
            2,
            Job::Normal {
                accesses: x_access.clone(),
                task: Box::new(|_| resume_unwind(Box::new(17u32))),
            },
        );
        scheduler.insert(
            None,
            x_access.clone(),
            1,
            Job::Normal {
                accesses: x_access,
                task: Box::new(|_| panic!("dependent task should not start")),
            },
        );
        let spawn = || {
            let (scheduler, owner) = (scheduler.clone(), owner.clone());
            loom::thread::spawn(move || scheduler.work(&owner))
        };
        let (worker, peer) = (spawn(), spawn());
        worker.join().unwrap();
        peer.join().unwrap();
        assert!(
            matches!(
                scheduler.state.lock().unwrap().graph.claim(true),
                Some((_, Job::Expansion { .. }))
            ),
            "workers must leave the coordinator-only expansion unclaimed"
        );
        let scheduler = loom::sync::Arc::try_unwrap(scheduler).ok().unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| scheduler.finish(false))).unwrap_err();
        assert_eq!(panic.downcast_ref::<u32>(), Some(&17));
    });
}
