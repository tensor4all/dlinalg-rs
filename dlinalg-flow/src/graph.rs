use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

pub(crate) type Id = usize;
pub(crate) type Accesses = BTreeMap<Id, Mode>;
type Key = (Option<Id>, Id);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Mode {
    Read,
    Write,
}

#[derive(Default)]
struct Order {
    writer: Option<Id>,
    readers: HashSet<Id>,
}

struct Node<J> {
    parent: Option<Id>,
    accesses: Accesses,
    blockers: usize,
    followers: Vec<Id>,
    staged: Vec<(usize, Id)>,
    // One for the closure plus one for each unfinished immediate child.
    remaining: usize,
    job: Option<J>,
    lane: usize,
}

pub(crate) struct Graph<J> {
    next: Id,
    order: HashMap<Key, Order>,
    nodes: HashMap<Id, Node<J>>,
    ready: [VecDeque<Id>; 3],
    pub(crate) outer: usize,
}

impl<J> Default for Graph<J> {
    fn default() -> Self {
        Self {
            next: 0,
            order: HashMap::new(),
            nodes: HashMap::new(),
            ready: Default::default(),
            outer: 0,
        }
    }
}

impl<J> Graph<J> {
    pub(crate) fn insert(&mut self, parent: Option<Id>, accesses: Accesses, lane: usize, job: J) {
        let id = self.next;
        self.next += 1;
        let mut blockers = 0;
        // INVARIANT: Child accesses are ordered in a separate namespace. The
        // parent already owns the enclosing reservation until its subtree ends.
        for (&datum, &mode) in &accesses {
            let order = self.order.entry((parent, datum)).or_default();
            if let Some(writer) = order.writer {
                self.nodes.get_mut(&writer).unwrap().followers.push(id);
                blockers += 1;
            }
            if mode == Mode::Write {
                for reader in order.readers.drain() {
                    self.nodes.get_mut(&reader).unwrap().followers.push(id);
                    blockers += 1;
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
                blockers,
                followers: Vec::new(),
                staged: Vec::new(),
                remaining: 1,
                job: Some(job),
                lane,
            },
        );
        if let Some(parent) = parent {
            self.nodes.get_mut(&parent).unwrap().remaining += 1;
        } else {
            self.outer += 1;
        }
        if blockers == 0 {
            if let Some(parent) = parent {
                self.nodes.get_mut(&parent).unwrap().staged.push((lane, id));
            } else {
                self.ready[lane].push_back(id);
            }
        }
    }

    pub(crate) fn writer(&self, datum: Id) -> Option<Id> {
        self.order
            .get(&(None, datum))
            .and_then(|order| order.writer)
    }

    pub(crate) fn claim(&mut self, coordinator: bool) -> Option<(Id, J)> {
        let first = usize::from(!coordinator);
        let id = self.ready[first..]
            .iter_mut()
            .find_map(VecDeque::pop_front)?;
        Some((id, self.nodes.get_mut(&id).unwrap().job.take().unwrap()))
    }

    pub(crate) fn complete_job(&mut self, id: Id) {
        for (lane, child) in self.nodes.get_mut(&id).unwrap().staged.drain(..) {
            self.ready[lane].push_back(child);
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
            for (datum, mode) in node.accesses {
                let key = (node.parent, datum);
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
            for follower in node.followers {
                let next = self.nodes.get_mut(&follower).unwrap();
                next.blockers -= 1;
                if next.blockers == 0 {
                    self.ready[next.lane].push_back(follower);
                }
            }
            let Some(parent) = node.parent else {
                self.outer -= 1;
                return;
            };
            id = parent;
        }
    }
}
