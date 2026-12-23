//! A fake network of several ranks in one process, with operations that
//! complete late and out of order.

// Each test binary uses its own part of this module.
#![allow(dead_code)]

use dlinalg_flow::{Fatal, Pending};
use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use threadteam::Pool;

/// Run `test` under a time limit; a hang is a failure, not a stuck CI job.
pub fn timed(seconds: u64, test: impl FnOnce() + Send + 'static) {
    let (done, finished) = mpsc::channel();
    let handle = thread::spawn(move || {
        test();
        done.send(()).unwrap();
    });
    match finished.recv_timeout(Duration::from_secs(seconds)) {
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("time limit of {seconds} s exceeded"),
        _ => handle.join().unwrap(),
    }
}

pub fn test_pool(width: usize) -> Pool {
    // The default 2 ms acquisition window can expire on oversubscribed CI runners.
    Pool::builder()
        .threads(width)
        .acquire_timeout(Duration::from_secs(2))
        .build()
        .unwrap()
}

#[derive(Default)]
struct Collective {
    signature: Option<usize>,
    contributed: Vec<bool>,
    sum: u64,
}

#[derive(Default)]
struct Message {
    value: Option<u64>,
    receiving: bool,
}

#[derive(Default)]
struct Wires {
    collectives: HashMap<(usize, usize), Collective>,
    // (chain, source, destination, tag)
    messages: HashMap<(usize, usize, usize, usize), Message>,
}

#[derive(Default)]
pub struct Network {
    wires: Mutex<Wires>,
}

/// One rank's end of one communicator. Deliberately neither `Send` nor `Sync`.
pub struct Comm {
    network: Arc<Network>,
    chain: usize,
    rank: usize,
    size: usize,
    collectives: Cell<usize>,
    random: Cell<u64>,
    _local: PhantomData<*const ()>,
}

enum Operation {
    Reduce(usize),
    Send(usize, usize),
    Receive(usize, usize),
}

/// An operation that stays incomplete for a number of polls after its partners
/// have arrived, so that operations started later often finish first.
pub struct Request {
    network: Arc<Network>,
    chain: usize,
    rank: usize,
    operation: Operation,
    delay: u64,
    pub value: u64,
}

impl Comm {
    pub fn new(network: &Arc<Network>, chain: usize, rank: usize, size: usize, seed: u64) -> Self {
        Self {
            network: network.clone(),
            chain,
            rank,
            size,
            collectives: Cell::new(0),
            random: Cell::new(seed | 1),
            _local: PhantomData,
        }
    }

    fn request(&self, operation: Operation) -> Request {
        let mut random = self.random.get();
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        self.random.set(random);
        Request {
            network: self.network.clone(),
            chain: self.chain,
            rank: self.rank,
            operation,
            delay: random % 40,
            value: 0,
        }
    }

    /// Sum over all ranks. Calls match across ranks by the order in which they
    /// are made, like MPI collectives; `signature` checks that they agree.
    pub fn all_reduce(&self, signature: usize, value: u64) -> Request {
        let sequence = self.collectives.get();
        self.collectives.set(sequence + 1);
        let mut wires = self.network.wires.lock().unwrap();
        let collective = wires.collectives.entry((self.chain, sequence)).or_default();
        assert_eq!(
            *collective.signature.get_or_insert(signature),
            signature,
            "collectives started in different orders"
        );
        collective.contributed.resize(self.size, false);
        collective.contributed[self.rank] = true;
        collective.sum = collective.sum.wrapping_add(value);
        drop(wires);
        self.request(Operation::Reduce(sequence))
    }

    pub fn send(&self, to: usize, tag: usize, value: u64) -> Request {
        let mut wires = self.network.wires.lock().unwrap();
        let message = wires
            .messages
            .entry((self.chain, self.rank, to, tag))
            .or_default();
        assert!(message.value.replace(value).is_none(), "tag reused");
        drop(wires);
        self.request(Operation::Send(to, tag))
    }

    pub fn receive(&self, from: usize, tag: usize) -> Request {
        let mut wires = self.network.wires.lock().unwrap();
        wires
            .messages
            .entry((self.chain, from, self.rank, tag))
            .or_default()
            .receiving = true;
        drop(wires);
        self.request(Operation::Receive(from, tag))
    }
}

impl Pending for Request {
    fn poll(&mut self) -> Result<bool, Fatal> {
        let wires = self.network.wires.lock().unwrap();
        let value = match self.operation {
            Operation::Reduce(sequence) => {
                let collective = &wires.collectives[&(self.chain, sequence)];
                collective
                    .contributed
                    .iter()
                    .all(|&x| x)
                    .then_some(collective.sum)
            }
            // A send completes only once the receiver is there (rendezvous).
            Operation::Send(to, tag) => wires.messages[&(self.chain, self.rank, to, tag)]
                .receiving
                .then_some(0),
            Operation::Receive(from, tag) => {
                wires.messages[&(self.chain, from, self.rank, tag)].value
            }
        };
        let Some(value) = value else {
            return Ok(false);
        };
        if self.delay > 0 {
            self.delay -= 1;
            return Ok(false);
        }
        self.value = value;
        Ok(true)
    }
}

/// Completes after `polls` polls.
pub struct After(pub u32);

impl Pending for After {
    fn poll(&mut self) -> Result<bool, Fatal> {
        if self.0 == 0 {
            return Ok(true);
        }
        self.0 -= 1;
        Ok(false)
    }
}

/// Completes once the closure says so.
pub struct When<F>(pub F);

impl<F: FnMut() -> bool> Pending for When<F> {
    fn poll(&mut self) -> Result<bool, Fatal> {
        Ok((self.0)())
    }
}
