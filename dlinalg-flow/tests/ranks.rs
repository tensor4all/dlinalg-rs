//! Several ranks in one process run the same random program; serial, parallel
//! and mixed mode must give the values of a sequential interpreter.

mod common;

use common::{Comm, Network, test_pool, timed};
use dlinalg_flow::Pending;
use dlinalg_flow::{Chain, Data, Flow, Options, Priority, Stats, Use, run};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use threadteam::Exec;

const DATA: usize = 4;
const CHAINS: usize = 2;
const PARTS: u64 = 7;

#[derive(Clone)]
enum Op {
    /// `dst = 3 dst + src + rank + tag`
    Local {
        tag: usize,
        src: usize,
        dst: usize,
    },
    /// Sum `x` over the ranks.
    Reduce {
        tag: usize,
        chain: usize,
        x: usize,
    },
    /// `dst` on `to` becomes `src` on `from`, in shared mode.
    Message {
        tag: usize,
        chain: usize,
        from: usize,
        to: usize,
        src: usize,
        dst: usize,
    },
    /// Sum parts of `y` over members, reduce over ranks, add into `x`; twice.
    Gang {
        tag: usize,
        chain: usize,
        x: usize,
        y: usize,
        width: usize,
    },
    Expand {
        input: usize,
        children: Vec<Op>,
    },
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

fn generate(
    random: &mut Random,
    ranks: usize,
    count: usize,
    depth: usize,
    tag: &mut usize,
) -> Vec<Op> {
    (0..count)
        .map(|_| {
            *tag += 1;
            let kinds = if depth == 0 { 5 } else { 3 };
            match random.below(kinds) {
                0 => Op::Local {
                    tag: *tag,
                    src: random.below(DATA),
                    dst: random.below(DATA),
                },
                1 => Op::Reduce {
                    tag: *tag,
                    chain: random.below(CHAINS),
                    x: random.below(DATA),
                },
                2 => {
                    let from = random.below(ranks);
                    Op::Message {
                        tag: *tag,
                        chain: random.below(CHAINS),
                        from,
                        to: (from + 1 + random.below(ranks - 1)) % ranks,
                        src: random.below(DATA),
                        dst: random.below(DATA),
                    }
                }
                3 => Op::Gang {
                    tag: *tag,
                    chain: random.below(CHAINS),
                    x: random.below(DATA),
                    y: random.below(DATA),
                    width: 1 + random.below(4),
                },
                _ => {
                    let input = random.below(DATA);
                    let count = 1 + random.below(4);
                    let mut children = generate(random, ranks, count, depth + 1, tag);
                    if random.below(3) == 0 {
                        children = vec![Op::Expand { input, children }];
                    }
                    Op::Expand { input, children }
                }
            }
        })
        .collect()
}

fn gang_part(x: u64, y: u64, part: u64) -> u64 {
    y.wrapping_add(part).wrapping_mul(x | 1)
}

/// The reference: every operation on all ranks at once, in program order.
fn interpret(program: &[Op], data: &mut [[u64; DATA]]) {
    for op in program {
        match *op {
            Op::Local { tag, src, dst } => {
                for (rank, data) in data.iter_mut().enumerate() {
                    data[dst] = data[dst]
                        .wrapping_mul(3)
                        .wrapping_add(data[src])
                        .wrapping_add((rank + tag) as u64);
                }
            }
            Op::Reduce { x, .. } => {
                let sum = data.iter().fold(0u64, |s, d| s.wrapping_add(d[x]));
                data.iter_mut().for_each(|d| d[x] = sum);
            }
            Op::Message {
                from, to, src, dst, ..
            } => data[to][dst] = data[from][src],
            Op::Gang { x, y, .. } => {
                for _ in 0..2 {
                    let sum = data.iter().fold(0u64, |sum, d| {
                        (0..PARTS).fold(sum, |s, p| s.wrapping_add(gang_part(d[x], d[y], p)))
                    });
                    data.iter_mut().for_each(|d| d[x] = d[x].wrapping_add(sum));
                }
            }
            Op::Expand { ref children, .. } => interpret(children, data),
        }
    }
}

struct Handles {
    data: Vec<Data<u64>>,
    chains: Vec<Chain<Comm>>,
}

/// The data and chains a subtree uses: `Some(true)` for write or exclusive.
#[derive(Default)]
struct Needs {
    data: [Option<bool>; DATA],
    chains: [Option<bool>; CHAINS],
}

fn need(slot: &mut Option<bool>, write: bool) {
    *slot = Some(write || *slot == Some(true));
}

impl Needs {
    fn add(&mut self, op: &Op, rank: usize) {
        match *op {
            Op::Local { src, dst, .. } => {
                need(&mut self.data[src], false);
                need(&mut self.data[dst], true);
            }
            Op::Reduce { chain, x, .. } => {
                need(&mut self.data[x], true);
                need(&mut self.chains[chain], true);
            }
            Op::Message {
                chain,
                from,
                to,
                src,
                dst,
                ..
            } => {
                if rank == from {
                    need(&mut self.data[src], false);
                    need(&mut self.chains[chain], false);
                } else if rank == to {
                    need(&mut self.data[dst], true);
                    need(&mut self.chains[chain], false);
                }
            }
            Op::Gang { .. } => unreachable!("no gangs inside expansions"),
            Op::Expand {
                input,
                ref children,
            } => {
                // A nested expansion's input must lie in the enclosing scope.
                need(&mut self.data[input], false);
                children.iter().for_each(|child| self.add(child, rank));
            }
        }
    }
}

fn submit<'env>(f: &mut Flow<'_, 'env>, h: &Arc<Handles>, rank: usize, op: &Op) {
    match *op {
        Op::Local { tag, src, dst } => {
            let (input, output) = (h.data[src].clone(), h.data[dst].clone());
            let priority = if tag % 3 == 0 {
                Priority::High
            } else {
                Priority::Normal
            };
            let accesses = [h.data[dst].write(), h.data[src].read()];
            f.task(priority, &accesses, move |ctx| {
                // One guard at a time: `src` may be `dst`.
                let value = *ctx.read(&input);
                let mut out = ctx.write(&output);
                *out = out
                    .wrapping_mul(3)
                    .wrapping_add(value)
                    .wrapping_add((rank + tag) as u64);
            });
        }
        Op::Reduce { tag, chain, x } => {
            let (input, output) = (h.data[x].clone(), h.data[x].clone());
            f.comm(
                &h.chains[chain],
                Use::Exclusive,
                &[h.data[x].write()],
                move |comm, ctx| Ok(comm.all_reduce(tag, *ctx.read(&input))),
                move |request, ctx| *ctx.write(&output) = request.value,
            );
        }
        Op::Message {
            tag,
            chain,
            from,
            to,
            src,
            dst,
        } => {
            if rank == from {
                let input = h.data[src].clone();
                f.comm(
                    &h.chains[chain],
                    Use::Shared,
                    &[h.data[src].read()],
                    move |comm, ctx| Ok(comm.send(to, tag, *ctx.read(&input))),
                    |_, _| {},
                );
            } else if rank == to {
                let output = h.data[dst].clone();
                f.comm(
                    &h.chains[chain],
                    Use::Shared,
                    &[h.data[dst].write()],
                    move |comm, _| Ok(comm.receive(from, tag)),
                    move |request, ctx| *ctx.write(&output) = request.value,
                );
            }
        }
        Op::Gang {
            tag,
            chain,
            x,
            y,
            width,
        } => {
            let (input, output) = (h.data[y].clone(), h.data[x].clone());
            let comm = h.chains[chain].clone();
            let sums: [AtomicU64; 2] = Default::default();
            let total = AtomicU64::new(0);
            f.gang(
                &[
                    h.data[x].write(),
                    h.data[y].read(),
                    h.chains[chain].exclusive(),
                ],
                move |_| width,
                move |member| {
                    for (step, sum) in sums.iter().enumerate() {
                        let value = *member.read(&output);
                        let other = if x == y { value } else { *member.read(&input) };
                        for part in (member.index() as u64..PARTS).step_by(member.width()) {
                            sum.fetch_add(gang_part(value, other, part), Relaxed);
                        }
                        if member.barrier().is_err() {
                            return;
                        }
                        // Any member may ask; here they take turns.
                        if member.index() == step % member.width() {
                            let buffer = vec![sum.load(Relaxed)];
                            let signature = 2 * tag + step;
                            let Ok(buffer) = member.comm(
                                &comm,
                                move |comm| {
                                    let request = comm.all_reduce(signature, buffer[0]);
                                    Ok(Lent { request, buffer })
                                },
                                |mut lent| {
                                    lent.buffer[0] = lent.request.value;
                                    lent.buffer
                                },
                            ) else {
                                return;
                            };
                            total.store(buffer[0], Relaxed);
                        }
                        if member.barrier().is_err() {
                            return;
                        }
                        if member.index() == 0 {
                            let mut out = member.write(&output);
                            *out = out.wrapping_add(total.load(Relaxed));
                        }
                        if member.barrier().is_err() {
                            return;
                        }
                    }
                },
            );
        }
        Op::Expand {
            input,
            ref children,
        } => {
            // Exactly what the children need on this rank, so that sibling
            // expansions stay independent where they can.
            let mut needs = Needs::default();
            children.iter().for_each(|child| needs.add(child, rank));
            let mut scope = Vec::new();
            for (datum, need) in h.data.iter().zip(needs.data) {
                match need {
                    Some(true) => scope.push(datum.write()),
                    Some(false) => scope.push(datum.read()),
                    None => {}
                }
            }
            for (chain, need) in h.chains.iter().zip(needs.chains) {
                match need {
                    Some(true) => scope.push(chain.exclusive()),
                    Some(false) => scope.push(chain.shared()),
                    None => {}
                }
            }
            let handles = h.clone();
            let children = children.clone();
            f.expand(&[h.data[input].read()], &scope, move |f, _| {
                for child in &children {
                    submit(f, &handles, rank, child);
                }
            });
        }
    }
}

/// A buffer that travels with its operation.
struct Lent {
    request: common::Request,
    buffer: Vec<u64>,
}

impl Pending for Lent {
    fn poll(&mut self) -> Result<bool, dlinalg_flow::Fatal> {
        self.request.poll()
    }
}

#[derive(Clone, Copy)]
struct Rank {
    participants: usize,
    serial: bool,
    limit: Option<NonZeroUsize>,
}

fn execute(program: &Arc<Vec<Op>>, seed: u64, ranks: &[Rank]) -> Vec<([u64; DATA], Stats)> {
    let network = Arc::new(Network::default());
    let size = ranks.len();
    let threads: Vec<_> = ranks
        .iter()
        .enumerate()
        .map(|(rank, &setup)| {
            let (program, network) = (program.clone(), network.clone());
            std::thread::spawn(move || {
                let pool = test_pool(setup.participants);
                let mut exec = Exec::new(&pool, setup.participants).unwrap();
                let mut result = [0; DATA];
                let options = Options {
                    serial: setup.serial,
                    live_limit: setup.limit,
                    multi_rank: true,
                    coordinator_tasks: false,
                    on_fatal: None,
                };
                let stats = run(&mut exec, options, |f| {
                    let data = (0..DATA)
                        .map(|i| f.register((10 * rank + i) as u64))
                        .collect();
                    let chains = (0..CHAINS)
                        .map(|c| {
                            let seed = seed ^ (977 * rank as u64 + 31 * c as u64);
                            f.chain(Comm::new(&network, c, rank, size, seed))
                        })
                        .collect();
                    let handles = Arc::new(Handles { data, chains });
                    for op in program.iter() {
                        submit(f, &handles, rank, op);
                    }
                    for (value, datum) in result.iter_mut().zip(&handles.data) {
                        *value = *f.wait(datum);
                    }
                });
                (result, stats)
            })
        })
        .collect();
    threads.into_iter().map(|t| t.join().unwrap()).collect()
}

#[test]
fn serial_parallel_and_mixed_ranks_agree_with_the_interpreter() {
    timed(60, || {
        let mut totals = Stats::default();
        for seed in 0..24u64 {
            let mut random = Random(seed);
            let ranks = 2 + random.below(2);
            let mut tag = 0;
            let program = Arc::new(generate(&mut random, ranks, 14, 0, &mut tag));
            let mut expected: Vec<[u64; DATA]> = (0..ranks)
                .map(|rank| std::array::from_fn(|i| (10 * rank + i) as u64))
                .collect();
            interpret(&program, &mut expected);
            for mode in ["serial", "parallel", "mixed"] {
                let setups: Vec<Rank> = (0..ranks)
                    .map(|rank| Rank {
                        participants: 2 + random.below(3),
                        serial: mode == "serial"
                            || (mode == "mixed" && rank % 2 == seed as usize % 2),
                        limit: NonZeroUsize::new([0, 1, 3][random.below(3)]),
                    })
                    .collect();
                for (rank, (result, stats)) in
                    execute(&program, seed, &setups).into_iter().enumerate()
                {
                    assert_eq!(result, expected[rank], "seed {seed}, {mode}, rank {rank}");
                    assert!(!stats.team_refused);
                    totals.comms += stats.comms;
                    totals.gangs += stats.gangs;
                    totals.expansions += stats.expansions;
                }
            }
        }
        // The programs are not trivial.
        assert!(totals.comms > 100 && totals.gangs > 50 && totals.expansions > 50);
    });
}
