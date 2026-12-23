//! Chains: the ordered resources that stand for communicators.

use crate::graph::Id;
use crate::{Access, Target};
use send_wrapper::SendWrapper;
use std::fmt;
use std::sync::{Arc, Weak};

/// How a communication task uses its chain.
///
/// See [`Flow::comm`](crate::Flow::comm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Start in program order with respect to every other use of the chain.
    /// Collectives must use this.
    Exclusive,
    /// Start in any order with respect to other shared uses. Concurrent
    /// messages between the same pair of ranks then need different tags.
    Shared,
}

/// A handle to a communicator owned by the run; see [`Flow::chain`](crate::Flow::chain).
///
/// The handle may be moved to any thread and may outlive the run, but it does
/// not own the communicator: the coordinator alone accesses it, and drops it
/// before [`run`](crate::run) ends. Dropping a handle never drops the
/// communicator.
pub struct Chain<C> {
    pub(crate) id: Id,
    pub(crate) owner: Arc<()>,
    pub(crate) comm: Weak<SendWrapper<C>>,
}

impl<C> Clone for Chain<C> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            owner: self.owner.clone(),
            comm: self.comm.clone(),
        }
    }
}

impl<C> fmt::Debug for Chain<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Chain")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl<C> Chain<C> {
    /// The communicator. Coordinator only, after checking that the chain
    /// belongs to the current run, which holds it until it ends.
    pub(crate) fn communicator(comm: &Weak<SendWrapper<C>>) -> Arc<SendWrapper<C>> {
        comm.upgrade().expect("the run holds its communicators")
    }

    fn access(&self, write: bool) -> Access<'_> {
        Access {
            id: self.id,
            owner: &self.owner,
            write,
            target: Target::Chain,
        }
    }

    /// Exclusive use of the chain, for the scope of an expansion or the
    /// accesses of a gang.
    ///
    /// ```
    /// # use dlinalg_flow::{run, Options};
    /// run(&mut threadteam::Exec::serial(), Options::default(), |f| {
    ///     let row = f.chain("row");
    ///     f.expand(&[], &[row.exclusive()], |_, _| {});
    /// });
    /// ```
    pub fn exclusive(&self) -> Access<'_> {
        self.access(true)
    }

    /// Shared use of the chain, for the scope of an expansion whose children
    /// only use it shared.
    ///
    /// ```
    /// # use dlinalg_flow::{run, Options};
    /// run(&mut threadteam::Exec::serial(), Options::default(), |f| {
    ///     let row = f.chain("row");
    ///     f.expand(&[], &[row.shared()], |_, _| {});
    /// });
    /// ```
    pub fn shared(&self) -> Access<'_> {
        self.access(false)
    }
}
