//! Exhaustive search over all schedules of small random programs for stuck
//! states: the model behind the rules of `docs/design/dataflow.md`, section 6.
//!
//! `DLINALG_FLOW_MODEL_PROGRAMS=N` searches `N` programs per row and prints the
//! table of section 6.4; the default is small enough for CI.

mod common;

use common::timed;
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A computation on one rank.
    Compute,
    /// A collective (all ranks) or a message (two ranks).
    Comm,
    /// A gang on all ranks, communicating once.
    Gang,
    /// An expansion on all ranks; its children follow it in the program.
    Expansion,
}

/// One operation, in program order.
#[derive(Clone, Debug)]
struct Item {
    kind: Kind,
    ranks: u32,
    parent: Option<usize>,
    /// Per rank: earlier siblings whose results this one reads.
    data: Vec<Vec<usize>>,
    /// Chains used, and those used exclusively.
    chains: u32,
    exclusive: u32,
    /// Gang width per rank.
    width: Vec<u8>,
}

struct Program {
    ranks: usize,
    workers: u8,
    limit: Option<usize>,
    items: Vec<Item>,
}

/// The rules in force; `true` everywhere is the executor.
#[derive(Clone, Copy)]
struct Rules {
    /// G1: the coordinator does not block while a gang communicates.
    poll: bool,
    /// G2: gangs one at a time, in program order.
    ordered: bool,
    /// G3: a gang taking all workers waits for all earlier operations,
    free: bool,
    /// ... counting an expansion as unfinished until its children are.
    subtree: bool,
    /// G4: all lanes of a gang are reserved together.
    together: bool,
    /// G5: the limit does not apply to children of an expansion.
    outer_limit: bool,
}

const ALL: Rules = Rules {
    poll: true,
    ordered: true,
    free: true,
    subtree: true,
    together: true,
    outer_limit: true,
};

// Status of an operation on a rank. A gang collecting `h` lanes one by one is
// `COLLECTING + h`.
const UNSUBMITTED: u8 = 0;
const SUBMITTED: u8 = 1;
const RUNNING: u8 = 2;
const DONE: u8 = 3;
const COLLECTING: u8 = 10;

struct Search<'a> {
    program: &'a Program,
    rules: Rules,
}

impl Search<'_> {
    fn at(&self, state: &[u8], rank: usize, item: usize) -> u8 {
        state[rank * self.program.items.len() + item]
    }

    fn on(&self, rank: usize) -> impl Iterator<Item = (usize, &Item)> {
        self.program
            .items
            .iter()
            .enumerate()
            .filter(move |(_, item)| item.ranks & (1 << rank) != 0)
    }

    /// Submit whatever can be submitted: the coordinator only turns to other
    /// work when submission is finished or held back.
    fn submit(&self, state: &mut [u8]) {
        let n = self.program.items.len();
        for rank in 0..self.program.ranks {
            loop {
                // An expansion is done once all its children are.
                for (i, item) in self.on(rank) {
                    if item.kind == Kind::Expansion
                        && state[rank * n + i] == RUNNING
                        && self
                            .on(rank)
                            .filter(|(_, child)| child.parent == Some(i))
                            .all(|(c, _)| state[rank * n + c] == DONE)
                    {
                        state[rank * n + i] = DONE;
                    }
                }
                let status = |i: usize| state[rank * n + i];
                let live = |outer_only: bool| {
                    self.on(rank)
                        .filter(|(_, item)| !outer_only || item.parent.is_none())
                        .filter(|(i, _)| !matches!(status(*i), UNSUBMITTED | DONE))
                        .count()
                };
                let room = |outer_only| self.program.limit.is_none_or(|l| live(outer_only) < l);
                // The next outer operation, and the next child of each open
                // expansion, in order.
                let next_outer = self
                    .on(rank)
                    .find(|(i, item)| item.parent.is_none() && status(*i) == UNSUBMITTED)
                    .filter(|_| room(self.rules.outer_limit));
                let next_child = self.on(rank).find(|(i, item)| {
                    status(*i) == UNSUBMITTED
                        && item.parent.is_some_and(|p| status(p) == RUNNING)
                        && (self.rules.outer_limit || room(false))
                });
                let Some((i, _)) = next_child.or(next_outer) else {
                    break;
                };
                state[rank * n + i] = SUBMITTED;
            }
        }
    }

    /// Data and chains allow `item` to start on `rank`.
    fn ready(&self, state: &[u8], rank: usize, i: usize) -> bool {
        let item = &self.program.items[i];
        item.data[rank]
            .iter()
            .all(|&j| self.at(state, rank, j) == DONE)
            && self
                .on(rank)
                .take_while(|(j, _)| *j < i)
                .all(|(j, previous)| {
                    let conflict = previous.parent == item.parent
                        && previous.chains & item.chains != 0
                        && (previous.exclusive | item.exclusive) & previous.chains & item.chains
                            != 0;
                    !conflict
                        || match previous.kind {
                            // A chain is released when the operation has started.
                            Kind::Comm => matches!(self.at(state, rank, j), RUNNING | DONE),
                            _ => self.at(state, rank, j) == DONE,
                        }
                })
    }

    fn successors(&self, state: &[u8]) -> Vec<Vec<u8>> {
        let program = self.program;
        let n = program.items.len();
        let mut next = Vec::new();
        let mut set = |changes: &[(usize, usize, u8)]| {
            let mut new = state.to_vec();
            for &(rank, i, value) in changes {
                new[rank * n + i] = value;
            }
            self.submit(&mut new);
            next.push(new);
        };
        for rank in 0..program.ranks {
            let used: u8 = self
                .on(rank)
                .map(|(i, item)| match (item.kind, self.at(state, rank, i)) {
                    (Kind::Compute, RUNNING) => 1,
                    (Kind::Gang, RUNNING) => item.width[rank],
                    (Kind::Gang, s) if s > COLLECTING => s - COLLECTING,
                    _ => 0,
                })
                .sum();
            let gang_running = self
                .on(rank)
                .any(|(i, item)| item.kind == Kind::Gang && self.at(state, rank, i) == RUNNING);
            for (i, item) in self.on(rank) {
                let status = self.at(state, rank, i);
                match item.kind {
                    Kind::Compute => {
                        if status == RUNNING {
                            set(&[(rank, i, DONE)]);
                        } else if status == SUBMITTED
                            && used < program.workers
                            && self.ready(state, rank, i)
                        {
                            set(&[(rank, i, RUNNING)]);
                        }
                    }
                    Kind::Comm => {
                        let blocked = !self.rules.poll && gang_running;
                        if status == SUBMITTED && !blocked && self.ready(state, rank, i) {
                            set(&[(rank, i, RUNNING)]);
                        }
                    }
                    Kind::Expansion => {
                        if status == SUBMITTED && self.ready(state, rank, i) {
                            set(&[(rank, i, RUNNING)]);
                        }
                    }
                    Kind::Gang => {
                        let width = item.width[rank];
                        if status == SUBMITTED {
                            let earlier = |j: usize| j < i;
                            if !self.ready(state, rank, i) {
                                continue;
                            }
                            if self.rules.ordered
                                && self.on(rank).any(|(j, other)| {
                                    earlier(j)
                                        && other.kind == Kind::Gang
                                        && self.at(state, rank, j) != DONE
                                })
                            {
                                continue;
                            }
                            let unfinished = |(j, other): (usize, &Item)| {
                                earlier(j)
                                    && self.at(state, rank, j) != DONE
                                    // Without `subtree`, an open expansion and
                                    // its children are overlooked.
                                    && (self.rules.subtree
                                        || other.parent.is_none() && other.kind != Kind::Expansion)
                            };
                            if self.rules.free
                                && width == program.workers
                                && self.on(rank).any(unfinished)
                            {
                                continue;
                            }
                        }
                        if self.rules.together {
                            if status == SUBMITTED && used + width <= program.workers {
                                set(&[(rank, i, RUNNING)]);
                            }
                        } else {
                            let held = match status {
                                SUBMITTED => 0,
                                s if s > COLLECTING => s - COLLECTING,
                                _ => continue,
                            };
                            if used < program.workers {
                                let value = if held + 1 == width {
                                    RUNNING
                                } else {
                                    COLLECTING + held + 1
                                };
                                set(&[(rank, i, value)]);
                            }
                        }
                    }
                }
            }
        }
        // Communication completes when every rank taking part has started it.
        for (i, item) in program.items.iter().enumerate() {
            if !matches!(item.kind, Kind::Comm | Kind::Gang) {
                continue;
            }
            let ranks = (0..program.ranks).filter(|r| item.ranks & (1 << r) != 0);
            if ranks.clone().all(|r| self.at(state, r, i) == RUNNING) {
                let changes: Vec<_> = ranks.map(|r| (r, i, DONE)).collect();
                set(&changes);
            }
        }
        next
    }

    /// Whether some schedule reaches a state from which nothing can happen.
    fn can_deadlock(&self) -> bool {
        let n = self.program.items.len();
        let mut start = vec![UNSUBMITTED; n * self.program.ranks];
        self.submit(&mut start);
        let mut seen = HashSet::from([start.clone()]);
        let mut stack = vec![start];
        while let Some(state) = stack.pop() {
            let next = self.successors(&state);
            if next.is_empty()
                && (0..self.program.ranks)
                    .any(|rank| self.on(rank).any(|(i, _)| self.at(&state, rank, i) != DONE))
            {
                return true;
            }
            for state in next {
                if seen.insert(state.clone()) {
                    stack.push(state);
                }
            }
        }
        false
    }
}

fn can_deadlock(program: &Program, rules: Rules) -> bool {
    Search { program, rules }.can_deadlock()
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

/// Maximum target size for two ranks (six operations); three ranks target at
/// most five. A final expansion can add up to two children past the target.
const SIZE: usize = 6;

fn item(
    random: &mut Random,
    kind: Kind,
    ranks: usize,
    workers: u8,
    parent: Option<usize>,
    items: &[Item],
) -> Item {
    let everyone = (1 << ranks) - 1;
    let mut chains = 0;
    let mut exclusive = 0;
    let on = match kind {
        Kind::Compute => 1 << random.below(ranks),
        Kind::Comm => {
            chains = 1 << random.below(2);
            if random.below(3) == 0 {
                // A message, in shared mode.
                let from = random.below(ranks);
                (1 << from) | (1 << ((from + 1 + random.below(ranks - 1)) % ranks))
            } else {
                exclusive = chains;
                everyone
            }
        }
        Kind::Gang => {
            chains = 1 << random.below(2);
            exclusive = chains;
            everyone
        }
        Kind::Expansion => everyone,
    };
    let data = (0..ranks)
        .map(|rank| {
            let siblings = items
                .iter()
                .enumerate()
                .filter(|(_, other)| other.parent == parent && other.ranks & on & (1 << rank) != 0);
            siblings
                .map(|(j, _)| j)
                .filter(|_| random.below(10) < 3)
                .collect()
        })
        .collect();
    let width = (0..ranks)
        .map(|_| {
            if random.below(2) == 0 {
                workers
            } else {
                1 + random.below(usize::from(workers.max(2) - 1)) as u8
            }
        })
        .collect();
    Item {
        kind,
        ranks: on,
        parent,
        data,
        chains,
        exclusive,
        width,
    }
}

fn generate(random: &mut Random) -> Program {
    let ranks = [2, 2, 3][random.below(3)];
    let workers = 1 + random.below(3) as u8;
    let limit = [None, Some(1), Some(2), Some(3)][random.below(4)];
    let size = 3 + random.below(if ranks == 2 { SIZE - 2 } else { SIZE - 3 });
    let mut items: Vec<Item> = Vec::new();
    while items.len() < size {
        let kind = [
            Kind::Compute,
            Kind::Comm,
            Kind::Comm,
            Kind::Gang,
            Kind::Expansion,
        ][random.below(5)];
        let parent = items.len();
        let new = item(random, kind, ranks, workers, None, &items);
        items.push(new);
        if kind == Kind::Expansion {
            for _ in 0..1 + random.below(2) {
                let kind = [Kind::Compute, Kind::Comm][random.below(2)];
                let child = item(random, kind, ranks, workers, Some(parent), &items);
                // The expansion holds its children's chains.
                items[parent].chains |= child.chains;
                items[parent].exclusive |= child.exclusive;
                items.push(child);
            }
        }
    }
    Program {
        ranks,
        workers,
        limit,
        items,
    }
}

const ROWS: [(&str, Rules); 7] = [
    ("all", ALL),
    ("without G1", Rules { poll: false, ..ALL }),
    (
        "without G2",
        Rules {
            ordered: false,
            ..ALL
        },
    ),
    ("without G3", Rules { free: false, ..ALL }),
    (
        "G3 ignoring expansions",
        Rules {
            subtree: false,
            ..ALL
        },
    ),
    (
        "without G4",
        Rules {
            together: false,
            ..ALL
        },
    ),
    (
        "without G5",
        Rules {
            outer_limit: false,
            ..ALL
        },
    ),
];

#[test]
fn rules_prevent_deadlock_and_each_needed_rule_has_a_counterexample() {
    let programs = std::env::var("DLINALG_FLOW_MODEL_PROGRAMS")
        .ok()
        .map_or(1500, |n| n.parse().expect("a program count"));
    let seconds = 60 + programs as u64 / 100;
    timed(seconds, move || {
        for (name, rules) in ROWS {
            let mut random = Random(1);
            let stuck = (0..programs)
                .filter(|_| can_deadlock(&generate(&mut random), rules))
                .count();
            println!("{name:24} programs {programs:7} can deadlock {stuck}");
            match name {
                // Rule G4 is implied by G2 and G3; see the tests below.
                "all" | "without G4" => assert_eq!(stuck, 0, "{name}"),
                // Too narrow for random programs; see the tests below.
                "G3 ignoring expansions" => {}
                _ => assert!(stuck > 0, "{name}: no counterexample"),
            }
        }
    });
}

/// Reserving lanes one by one is harmless while gangs are ordered (G2). Without
/// that order it lets two gangs each hold some lanes of one rank for ever.
#[test]
fn partial_reservation_deadlocks_only_once_gangs_are_unordered() {
    timed(60, || {
        let gang = |chain: u32| Item {
            kind: Kind::Gang,
            ranks: 0b11,
            parent: None,
            data: vec![Vec::new(); 2],
            chains: chain,
            exclusive: chain,
            width: vec![3, 3],
        };
        let program = Program {
            ranks: 2,
            workers: 4,
            limit: None,
            items: vec![gang(1), gang(2)],
        };
        let partial = Rules {
            together: false,
            ..ALL
        };
        let unordered = Rules {
            ordered: false,
            ..ALL
        };
        assert!(!can_deadlock(&program, partial));
        assert!(can_deadlock(
            &program,
            Rules {
                together: false,
                ..unordered
            }
        ));
        // With all lanes together, two gangs of three of four workers cannot
        // both hold lanes; they can still disagree across ranks.
        let one_rank = Program {
            items: program
                .items
                .iter()
                .map(|item| Item {
                    ranks: 0b01,
                    ..item.clone()
                })
                .collect(),
            ..program
        };
        assert!(!can_deadlock(&one_rank, unordered));
        assert!(can_deadlock(
            &one_rank,
            Rules {
                together: false,
                ..unordered
            }
        ));
    });
}

/// A gang taking every worker must wait for the children of an earlier
/// expansion, not only for earlier plain operations.
#[test]
fn a_full_gang_must_wait_for_the_children_of_an_expansion() {
    timed(60, || {
        let item = |kind, ranks, parent, data, chain| Item {
            kind,
            ranks,
            parent,
            data,
            chains: chain,
            exclusive: chain,
            width: vec![2, 2],
        };
        let none = || vec![Vec::new(); 2];
        let program = Program {
            ranks: 2,
            workers: 2,
            limit: None,
            items: vec![
                item(Kind::Expansion, 0b11, None, none(), 1),
                item(Kind::Compute, 0b01, Some(0), none(), 0),
                item(Kind::Comm, 0b11, Some(0), vec![vec![1], Vec::new()], 1),
                // On rank 1 the gang reads what the expansion produced.
                item(Kind::Gang, 0b11, None, vec![Vec::new(), vec![0]], 2),
            ],
        };
        assert!(!can_deadlock(&program, ALL));
        let overlooked = Rules {
            subtree: false,
            ..ALL
        };
        assert!(can_deadlock(&program, overlooked));
    });
}

/// With the limit applied to children, an expansion holding the only slot can
/// never submit its own child.
#[test]
fn the_limit_must_not_hold_back_children() {
    timed(60, || {
        let item = |kind, parent| Item {
            kind,
            ranks: 0b1,
            parent,
            data: vec![Vec::new()],
            chains: 0,
            exclusive: 0,
            width: vec![1],
        };
        let program = Program {
            ranks: 1,
            workers: 1,
            limit: Some(1),
            items: vec![item(Kind::Expansion, None), item(Kind::Compute, Some(0))],
        };
        assert!(!can_deadlock(&program, ALL));
        let limited = Rules {
            outer_limit: false,
            ..ALL
        };
        assert!(can_deadlock(&program, limited));
    });
}
