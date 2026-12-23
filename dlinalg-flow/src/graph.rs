use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub(crate) type Id = usize;
pub(crate) type Accesses = BTreeMap<Id, Mode>;
type Key = (Option<Id>, Id);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Mode {
    Read,
    Write,
}

/// What a node is, which decides who runs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Comm,
    Expansion,
    High,
    Normal,
    Gang,
}

impl Kind {
    /// Index of the ready queue; gangs are ordered separately.
    fn lane(self) -> Option<usize> {
        match self {
            Kind::Comm => Some(0),
            Kind::Expansion => Some(1),
            Kind::High => Some(2),
            Kind::Normal => Some(3),
            Kind::Gang => None,
        }
    }
}

#[derive(Default)]
struct Order {
    writer: Option<Id>,
    readers: HashSet<Id>,
}

struct Node<J> {
    parent: Option<Id>,
    accesses: Accesses,
    // Keys released when the operation starts (chains of communication tasks).
    early: Vec<Id>,
    blockers: usize,
    followers: Vec<Id>,
    on_start: Vec<Id>,
    staged: Vec<Id>,
    // One for the closure plus one for each unfinished immediate child.
    remaining: usize,
    job: Option<J>,
    kind: Kind,
}

type Ready = [VecDeque<Id>; 4];

pub(crate) struct Graph<J> {
    next: Id,
    order: HashMap<Key, Order>,
    nodes: HashMap<Id, Node<J>>,
    ready: Ready,
    // Unfinished outer nodes; ids increase in program order.
    outer: BTreeSet<Id>,
    // Unfinished gangs in program order.
    gangs: VecDeque<Id>,
    /// Unfinished nodes other than communication tasks.
    pub(crate) compute: usize,
}

impl<J> Default for Graph<J> {
    fn default() -> Self {
        Self {
            next: 0,
            order: HashMap::new(),
            nodes: HashMap::new(),
            ready: Default::default(),
            outer: BTreeSet::new(),
            gangs: VecDeque::new(),
            compute: 0,
        }
    }
}

fn unblock<J>(nodes: &mut HashMap<Id, Node<J>>, ready: &mut Ready, followers: Vec<Id>) {
    for follower in followers {
        let next = nodes.get_mut(&follower).unwrap();
        next.blockers -= 1;
        if next.blockers == 0
            && let Some(lane) = next.kind.lane()
        {
            ready[lane].push_back(follower);
        }
    }
}

impl<J> Graph<J> {
    pub(crate) fn outer_len(&self) -> usize {
        self.outer.len()
    }

    pub(crate) fn insert(
        &mut self,
        parent: Option<Id>,
        accesses: Accesses,
        early: Vec<Id>,
        kind: Kind,
        job: J,
    ) -> Id {
        let id = self.next;
        self.next += 1;
        let mut blockers = 0;
        // INVARIANT: Child accesses are ordered in a separate namespace. The
        // parent already owns the enclosing reservation until its subtree ends.
        for (&datum, &mode) in &accesses {
            let order = self.order.entry((parent, datum)).or_default();
            let mut after = |nodes: &mut HashMap<Id, Node<J>>, previous: Id| {
                let previous = nodes.get_mut(&previous).unwrap();
                if previous.early.contains(&datum) {
                    previous.on_start.push(id);
                } else {
                    previous.followers.push(id);
                }
                blockers += 1;
            };
            if let Some(writer) = order.writer {
                after(&mut self.nodes, writer);
            }
            if mode == Mode::Write {
                for reader in order.readers.drain() {
                    after(&mut self.nodes, reader);
                }
                order.writer = Some(id);
            } else {
                order.readers.insert(id);
            }
        }
        self.nodes.insert(
            id,
            Node {
                parent,
                accesses,
                early,
                blockers,
                followers: Vec::new(),
                on_start: Vec::new(),
                staged: Vec::new(),
                remaining: 1,
                job: Some(job),
                kind,
            },
        );
        self.compute += usize::from(kind != Kind::Comm);
        if kind == Kind::Gang {
            self.gangs.push_back(id);
        }
        if let Some(parent) = parent {
            self.nodes.get_mut(&parent).unwrap().remaining += 1;
        } else {
            self.outer.insert(id);
        }
        if blockers == 0 {
            if let Some(parent) = parent {
                self.nodes.get_mut(&parent).unwrap().staged.push(id);
            } else if let Some(lane) = kind.lane() {
                self.ready[lane].push_back(id);
            }
        }
        id
    }

    pub(crate) fn writer(&self, datum: Id) -> Option<Id> {
        self.order
            .get(&(None, datum))
            .and_then(|order| order.writer)
    }

    /// Take the next ready node of one of the given kinds, in the given order.
    pub(crate) fn claim(&mut self, kinds: &[Kind]) -> Option<(Id, J)> {
        let id = kinds
            .iter()
            .find_map(|kind| self.ready[kind.lane()?].pop_front())?;
        Some((id, self.take_job(id)))
    }

    fn take_job(&mut self, id: Id) -> J {
        self.nodes.get_mut(&id).unwrap().job.take().unwrap()
    }

    /// The earliest unfinished gang, if its data and chains are free and it has
    /// not been launched. No later gang is ever offered (rule G2).
    pub(crate) fn front_gang(&self) -> Option<Id> {
        let &id = self.gangs.front()?;
        let node = &self.nodes[&id];
        (node.blockers == 0 && node.job.is_some()).then_some(id)
    }

    /// Whether everything submitted before this outer node has finished (rule G3).
    pub(crate) fn oldest_outer(&self, id: Id) -> bool {
        self.outer.first() == Some(&id)
    }

    pub(crate) fn launch_gang(&mut self, id: Id) -> J {
        self.take_job(id)
    }

    fn forget(&mut self, key: Key, mode: Mode, id: Id) {
        if let Some(order) = self.order.get_mut(&key) {
            match mode {
                Mode::Read => {
                    order.readers.remove(&id);
                }
                Mode::Write if order.writer == Some(id) => order.writer = None,
                Mode::Write => (),
            }
            if order.writer.is_none() && order.readers.is_empty() {
                self.order.remove(&key);
            }
        }
    }

    /// The operation of a communication task has started: release its chain.
    pub(crate) fn started(&mut self, id: Id) {
        let node = self.nodes.get_mut(&id).unwrap();
        let parent = node.parent;
        let early: Vec<(Id, Mode)> = node
            .early
            .iter()
            .map(|datum| (*datum, node.accesses[datum]))
            .collect();
        let followers = std::mem::take(&mut node.on_start);
        for (datum, mode) in early {
            self.forget((parent, datum), mode, id);
        }
        unblock(&mut self.nodes, &mut self.ready, followers);
    }

    pub(crate) fn complete_job(&mut self, id: Id) {
        let node = self.nodes.get_mut(&id).unwrap();
        self.compute -= usize::from(node.kind != Kind::Comm);
        for child in std::mem::take(&mut node.staged) {
            if let Some(lane) = self.nodes[&child].kind.lane() {
                self.ready[lane].push_back(child);
            }
        }
        self.complete(id);
    }

    fn complete(&mut self, mut id: Id) {
        loop {
            let node = self.nodes.get_mut(&id).unwrap();
            node.remaining -= 1;
            if node.remaining != 0 {
                return;
            }
            let node = self.nodes.remove(&id).unwrap();
            if node.kind == Kind::Gang {
                debug_assert_eq!(self.gangs.front(), Some(&id));
                self.gangs.pop_front();
            }
            for (datum, mode) in node.accesses {
                if !node.early.contains(&datum) {
                    self.forget((node.parent, datum), mode, id);
                }
            }
            unblock(&mut self.nodes, &mut self.ready, node.followers);
            let Some(parent) = node.parent else {
                self.outer.remove(&id);
                return;
            };
            id = parent;
        }
    }
}
