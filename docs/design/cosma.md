# COSMA planner

The first step of [#44](https://github.com/tensor4all/dlinalg-rs/issues/44)
keeps planning internal to dlinalg and independent of MPI. The inputs are
`[m, n, k]`, available ranks and a per-rank limit in scalar elements.
Divide a byte budget by the scalar size, rounding down. All ranks must use
the same inputs. A zero dimension skips multiplication entirely. Scaling C
when k is zero remains the executor's responsibility.

## Schedule

The planner adapts [COSMA v2.8.4](https://github.com/eth-cscs/COSMA/tree/2df0432ce9b2863c556bb634f7b2c7d1f5b6fc1e/src/cosma)
(`Strategy::square_strategy`, `balanced_divisors` and `Interval::subinterval`).
It uses COSMA's default minimum local dimension of 200 for splits. It
scores all eligible divisor candidates by active rank count and then
by distance from a cube. Integer scoring avoids platform-dependent ties.
The parallel factors are consumed on the longest eligible axis first.
If the resulting plan exceeds the limit, halve the longest dimension
sequentially and retry. A budget error reports the smallest estimate
visited by this heuristic. Other schedules may fit.

Only ranks in `0..active` own work. Each recursive step partitions one
half-open interval at floor(i × length / parts) relative to its start.
Sequential siblings reuse the rank group. Parallel siblings divide it
equally. This gives disjoint ownership of multiplication triples. Leaves
sharing output coordinates across k contribute to the same C.

## Cost model

Traffic counts aggregate payload elements sent in the recursive algorithm.
Each parallel split into p groups costs p − 1 copies of the opposite
matrix in that subproblem (B for m, A for n, partial C for k).
Redistribution traffic depends on the source layout and remains separate.

Peak counts the following live storage per active rank, rounding up each
share and using the larger child on uneven splits.

* Resident A, B and C each occupy their area divided by the active count.
* Keep the initial redistribution staging share for every matrix, plus the
  two largest subsequent expansion buffers. Each expansion uses the current
  opposite area divided by the child group size. Staging remains live when a
  sequential split has to revisit a sibling; it is not interchangeable with
  an expansion buffer.
* Reserve one local A, B and C at the largest leaf for packing and
  accumulation scratch. Sequential siblings reuse the same storage.

The estimate assumes balanced packed shares, including the initial
redistribution buffers. Before using it for block-cyclic inputs, the mapper
must account for actual local ownership, padding and any extra workspace.
The executor must check those bounds before communication. MPI internal
storage and allocator overhead are outside this payload estimate.

The planner checks the accepted schedule and rejects it if its final local
columns cannot be distributed among the ranks sharing them: final `k` must be at least the
product of parallel `n` splits, and final `n` must be at least the larger of
the products of parallel `m` and `k` splits. This is the final validity check
from COSMA's strategy. Over-budget candidates are replanned before this
check, so a later sequential split can produce a valid schedule within the
limit; an invalid schedule that fits the limit is rejected before reaching
the executor.

## Verification record

Fixed schedules in `dlinalg/src/cosma/tests.rs` were obtained by compiling
the pinned strategy, math utilities and environment variable sources and
reading the strategy's P, step types, dimensions and divisors. The tests
cover six generous budgets and one constrained schedule. The constrained
case uses different limits because dlinalg also reserves resident and
scratch space. The tests check modeled storage and traffic independently.
Actual allocations and communication remain to be measured with execution.
