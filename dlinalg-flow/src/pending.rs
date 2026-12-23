//! The interface of an operation in flight.

use std::fmt;

/// A failure after which the run cannot continue, such as an MPI error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fatal(String);

impl Fatal {
    /// Describe the failure.
    ///
    /// ```
    /// assert_eq!(dlinalg_flow::Fatal::new("lost rank").to_string(), "lost rank");
    /// ```
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for Fatal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Fatal {}

/// A started operation, such as a nonblocking MPI request.
///
/// It is created, polled and dropped on the coordinator only, so it need not be
/// `Send`. It owns its buffers until the operation has completed.
///
/// ```
/// use dlinalg_flow::{Fatal, Pending};
/// struct Ready;
/// impl Pending for Ready {
///     fn poll(&mut self) -> Result<bool, Fatal> {
///         Ok(true)
///     }
/// }
/// assert_eq!(Ready.poll(), Ok(true));
/// ```
pub trait Pending {
    /// Test for completion without blocking. `Ok(true)` means complete; the
    /// executor does not poll again after that.
    ///
    /// # Errors
    /// A returned error is fatal to the run.
    fn poll(&mut self) -> Result<bool, Fatal>;
}
