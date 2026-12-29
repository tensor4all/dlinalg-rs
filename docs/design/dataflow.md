## Tile dataflow executor: design

Status: normal tasks, scoped expansions, communication tasks, chains and gangs are implemented in `dlinalg-flow`. The MPI adapter is not (section 12).

> **Provenance** — Written by AI (model: `claude-opus-5-6`, Claude Code) at the project owner's request. Not yet reviewed by a human.

## 1. Purpose

A rank-local executor for tiled dense linear algebra that mixes computation and MPI. The algorithm submits tasks in program order. The executor derives dependencies from the data each task reads and writes, and runs independent tasks concurrently on a [threadteam](https://github.com/tensor4all/threadteam-rs) team.

The first user is a Rust port of the CPU part of [DLA-Future](https://github.com/eth-cscs/DLA-Future) (BSD-3-Clause, read at `09fe442`). DLA-Future runs on the C++ task runtime pika; this executor replaces the part of pika that DLA-Future needs.

Not in scope: scheduling across ranks, work stealing between ranks, GPU, `async`/`await`, and the solver itself.

### Decisions

| Topic | Decision |
|---|---|
| Base | threadteam only. hataori is not used, and the executor has no MPI dependency |
| Threads | Use the caller's `Exec`; never create a pool |
| Participant 0 | Coordinator: submission, expansion and all MPI. No computation when more than one rank takes part unless `Options::coordinator_tasks` is set; then it also runs normal tasks, never a gang member |
| Participants 1 to C | Workers: computation only, never MPI |
| MPI level | `MPI_THREAD_FUNNELED` |
| Kernels in a task | Sequential (`Par::Seq` in colmat) |
| Location | Own crate inside the eigensolver repository |

## 2. Structure

```text
algorithm (Cholesky, band reduction, ...)      submits tasks
        |
tile dataflow executor                         this document
        |                        |
threadteam team            Pending trait       implemented by the solver with rsmpi-rt
```

```text
participant 0   submission -> expansion -> start and test communication -> ...
participant 1   task  task  gang member 0  task
participant 2   task  gang member 1        task
participant C   task  task  task  task         at least one worker stays outside a gang
```

### Why a dedicated coordinator

- Communication progresses regardless of how long the compute tasks run.
- MPI handles stay on one thread.
- Its cost is one core per rank: 12.5 % of 8 cores, 1.6 % of 64.

pika offers the same as an option (`PIKA_MPI_ENABLE_POOL`, off by default; not created on one rank or with fewer than two threads). Without it, pika's compute threads poll between tasks, and DLA-Future requires `MPI_THREAD_MULTIPLE`.

With a single rank (`Options::multi_rank` false) the coordinator also computes while it waits, unless an operation is in flight or a gang runs. With several ranks, `Options::coordinator_tasks` (off by default) lets the coordinator run normal tasks as well; it never joins a gang and does not poll MPI while a task runs.

## 3. Task kinds

### 3.1 Normal task

Runs once on one worker. Declares a list of data to read and a list to write. Priority is `High` (next panel) or `Normal`; priority changes only the choice among ready tasks, never the order of accesses.

### 3.2 Communication task

Started by the coordinator and finished when its request completes.

A **chain** is an ordered resource standing for one communicator. Collectives take the chain exclusively, so they start in submission order even when a later one is ready first; collectives then match across ranks. The chain is released when the operation has *started*, so several operations can be in flight.

Point-to-point operations may take the chain in shared mode and then start in any order. In that case the algorithm must give concurrent messages between the same pair of ranks different tags.

A communication task has two closures, both run on the coordinator. `start` begins the operation and returns a `Pending` that owns the buffers; `finish` receives the completed `Pending`, for example to copy a received buffer into a tile. The data the task declares stay reserved until `finish` returns; only the chain is released early.

The coordinator also starts and tests operations inside every submission call, so communication progresses while the outer closure is still submitting. A closure that computes for a long time between submissions delays it.

### 3.3 Gang task

Runs on `width` workers at once, which share a barrier. DLA-Future uses this for the panel factorization, the T factor and the rank-one problem of divide and conquer. `width` may depend on input values and is computed when the gang starts.

Some gangs communicate between barriers; the panel factorization performs two all-reduces per matrix column. A member cannot call MPI, so it hands the operation and its buffer to the coordinator, waits, and gets the buffer back. While waiting for the result, the coordinator keeps progressing every other request.

The barrier is our own, because threadteam's barrier spans the whole team. It spins, then sleeps, and is released on cancellation. A collected worker waits at this barrier before the body starts.

The width is clamped to the number of workers. A gang holds its chains exclusively until every member has returned. A member lends a buffer by moving it into its request and getting it back from the reply; nothing is copied.

### 3.4 Expansion

In divide and conquer, the size of the matrix product is known only after deflation. An expansion reserves its position first and submits its contents later.

- It declares **inputs**, whose values it waits for, and a **scope**: the data and chains its children may use.
- A chain in the scope is held until every descendant has finished.
- The coordinator calls the closure once the inputs and preceding conflicting accesses to the scope have finished (for a chain: preceding communication tasks have started). Children take the reserved position in every access order. The executor releases children when the closure returns, so its input guards cannot conflict with child writes, and holds the enclosing reservation until every descendant finishes.
- Expansions holding the same chain exclusively therefore do not overlap. Divide and conquer gives independent merges different chains.
- A child using anything outside the scope is a programming error and is rejected.
- An expansion may contain expansions but no gangs (see rule G2).

The alternative, waiting on the coordinator for the value before submitting more, would stop all submission and serialize independent merges.

### 3.5 Mapping from DLA-Future

| DLA-Future | Here |
|---|---|
| read / read-write tile senders | access lists |
| `transformMPI` | communication task |
| communicator pipelines | chains |
| `bulk` with a barrier | gang |
| `bulk` without a barrier | expansion into normal tasks |
| submission from inside a task (merge step) | expansion |
| waiting for MPI inside a task (Givens rotations, permutations) | separate compute and communication tasks inside an expansion |
| semaphores between bulge-chasing sweeps | access order on blocks of the band, section 7 |

## 4. Interface

```rust
pub trait Pending {
    /// Called only by the coordinator. Never blocks.
    fn poll(&mut self) -> Result<bool, Fatal>;
}

run(&mut exec, options, |f| {
    let tile = f.register(data);
    let k = f.register(0usize);
    let row = f.chain(row_comm);            // the communicator stays on the coordinator

    f.task(Priority::High, &[a.read(), tile.write()], |ctx| { .. });
    f.comm(&row, Use::Exclusive, &[buf.write()],
           |comm, ctx| start_broadcast(comm, ctx),     // -> Result<impl Pending, Fatal>
           |done, ctx| { .. });
    f.gang(&[panel.write(), col.exclusive()], |ctx| width,
           |member| { member.barrier()?; member.comm(&col, start, finish)?; });
    f.expand(&[k.read()], &[e1.read(), e0.write(), row.shared()], |children, ctx| { .. });
});
```

`run` returns when every task and request has finished. Closures may borrow data of the caller, as with `std::thread::scope`. The outer closure, expansion closures, `start`, `finish` and the width closure run on the calling thread and need not be `Send`. Task and gang bodies run on workers.

`f.wait(&x)` lets the outer closure wait for a value while the coordinator keeps working. It is meant for the end of an algorithm, since it holds back further submission.

## 5. Order and determinism

The **program order** is the order of submission, with the children of an expansion placed at the position of the expansion.

- Accesses to one datum follow program order. Consecutive reads may overlap.
- Results are therefore independent of thread timing if the kernels are deterministic.
- **Gangs are an exception to thread-count independence.** Their members form partial sums or products, so rounding depends on how the work is divided. A gang that needs identical results for every thread count must divide its work into a number of parts fixed by the problem size, not by `width`.
- The rank-one gang of divide and conquer divides its work by local tile columns and combines partial products in their order, so its results do not depend on the number of workers.
- Reduction results also depend on the MPI library. MPI recommends, but does not require, the same result for the same arguments and ranks.

So "bitwise equal in serial and parallel mode" is required of Cholesky, which has no gang, and of gangs with a fixed division. It is not required of the full eigensolver.

## 6. Absence of deadlock

### 6.1 Rules of the executor

- **G1. The coordinator never blocks in MPI.** It only starts and tests operations, also on behalf of a gang.
- **G2. Gangs run one at a time and in program order.** A gang starts only when all earlier gangs on the rank have finished.
- **G3. A gang leaves one worker free.** If it takes all workers, it starts only when all earlier tasks on the rank have finished. With one worker, this applies to every gang. An expansion counts as unfinished until all its children have finished.
- **G4. All lanes of a gang are reserved together.** While a gang collects workers, the workers it does not need keep running normal tasks. No gang collects a worker before G2 and G3 let it start. Section 6.4 shows that deadlock freedom does not depend on reserving the lanes together while G2 and G3 hold; the executor does it anyway, so that it does not depend on G2 alone. A gang wider than the number of free workers waits until enough workers are free at once, so under a steady supply of tasks it can wait for the queue to drain.
- **G5. The limit on live tasks applies only to the outer submission,** never to children of an expansion.

### 6.2 Requirements on the algorithm

- **A1.** One order of all operations of all ranks exists such that every rank submits its part in this order, and matching sends, receives and collectives share a position. An algorithm written as one program for all ranks satisfies this naturally.
- **A2.** Kernels terminate. Normal tasks do not wait for other tasks or for MPI.
- **A3.** Operations inside a gang match across ranks, and the gang holds its chains exclusively.

### 6.3 Argument

Suppose the program is not finished, and let X be the first unfinished operation in the order of A1. Everything before X is finished.

- *X is not submitted on some rank.* The coordinator there is held back only by the task limit or `wait`, both of which concern operations before X. These are finished, so submission continues. If X lies in an expansion, its inputs come earlier and are finished, so it is expanded; by G5 the limit does not stop it.
- *X is a computation.* It is ready. A gang taking all workers cannot be running, because by G3 it would have waited for X. So some worker is outside any gang, finishes its current task and eventually takes X.
- *X is a communication.* On every rank its data and earlier chain users are finished. By G1 the coordinators start it, and MPI completes it.
- *X is a gang.* By G2 no later gang is running on any rank, and earlier ones are finished. Workers become free as normal tasks end, so X starts on every rank. By G1 and A3 its communication completes.

In each case X finishes, which contradicts a permanent stop.

"Eventually takes X" needs a fair choice among ready tasks. Because the program is finite, any choice is fair enough.

### 6.4 Check by search

A small model is searched exhaustively over all schedules of random programs: 2 or 3 ranks, 1 to 3 workers, 3 to 8 operations (at most 7 with 3 ranks), counting the children of expansions (collectives, messages in shared mode, computations, gangs, expansions with one or two children, each a computation, a collective or a message), two chains, and a limit of 1 to 3 live outer tasks or none. It is the test [`dlinalg-flow/tests/model.rs`](../../dlinalg-flow/tests/model.rs); `DLINALG_FLOW_MODEL_PROGRAMS=30000` gives this table (CI searches 1500 programs per row):

| Rules | Programs | Programs that can deadlock |
|---|---:|---:|
| all | 30000 | 0 |
| without G1 | 30000 | 1325 |
| without G2 | 30000 | 442 |
| without G3 | 30000 | 22 |
| G3 not counting the children of expansions | 30000 | 3 |
| without G4 (lanes reserved one by one) | 30000 | 0 |
| without G5 (limit applied to children) | 30000 | 7243 |

G1, G2, G3 and G5 are therefore necessary. **G4 is not needed** while G2 and G3 hold: only one gang at a time collects workers on a rank, and it starts collecting only when the workers it lacks are running tasks that end. It matters once G2 is dropped: two gangs can then each hold some lanes of one rank for ever, which the model tests show with a hand-made program. The trade-off of reserving all lanes together is described under G4 in §6.1.

## 7. Bulge chasing without suspended tasks

In DLA-Future, each sweep of the band to tridiagonal reduction is a long task that waits on a semaphore at every step until the previous sweep is far enough ahead. pika can suspend such a task. An operating-system thread would block a worker, violating A2.

Instead the band is divided into blocks of columns and each sweep into chunks. Chunk `j` of a sweep holds the steps whose first column lies in block `j`. A step writes `band` columns, so with blocks at least `band` wide the chunk writes block `j` and at most the first columns of block `j + 1`. The access order then lets sweep `s + 1` follow sweep `s` at a distance of about two chunks. The sweep's own state, its reflector, is one more datum passed from chunk to chunk.

This needs no new task kind, and no shared mutable band. Its costs are more tasks, and kernels that must handle a step lying across two blocks, as DLA-Future's distributed version does.

Across ranks the blocks are dealt in groups. At a group boundary the first `band` columns of the next block (all of it, if it is narrower than two bands) are a datum of their own, which visits the previous rank for each chunk that needs it, and the reflector moves on to the next rank.

Measured on one rank with 4 cores pinned via `taskset -c 0-3` on an idle slot (AMD Ryzen AI 9 HX 470, 12 cores, SMT off, `performance` governor, boost enabled, `top` 99.2% idle before launch):

```sh
cargo build --locked --release -p dlinalg --features mpi --bench eigensolver
exe=$(find target/release/deps -maxdepth 1 -name 'eigensolver-*' ! -name '*.d' | head -n 1)
taskset -c 0-3 mpiexec -n 1 "$exe" \
  --stage band_to_tridiagonal --n 4096 --tile 16 --band 16 --chunk 256 \
  --coordinator dedicated --threads 4 --repeats 3
```

The same program measures the variants of the table: `--serial` for sequential, `--stage thread_per_sweep` for one thread per sweep, and `--chunk <factor * band>` for the task block widths. The table below was measured with the earlier standalone bench target before it was folded into `eigensolver`.

`f64`, order 4096, 4 threads, best of 3 (s). "One thread per sweep" is the semaphore scheme with a lock per `band` columns. "Tasks (default)" uses `max(2 * band, 256)` columns (256 columns at all four band widths); "Tasks (best)" is the fastest tested block width (`factor * band` for `factor` in 1, 2, 4, 8, 16); "Tasks (1 × band)" is the narrowest block width.

| Band | Sequential (s) | One thread per sweep (s) | Tasks, default 256 (s) | Tasks, best (s) | Tasks, 1 × band (s) | Default / semaphore | 1 × band / semaphore |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1.439 | 0.361 | 0.597 | 0.597 (256) | 1.760 | 1.65× | 4.88× |
| 32 | 2.413 | 0.641 | 0.891 | 0.878 (128) | 1.420 | 1.39× | 2.22× |
| 64 | 4.425 | 1.193 | 1.513 | 1.431 (128) | 1.572 | 1.27× | 1.32× |
| 128 | 8.230 | 2.335 | 2.713 | 2.494 (128) | 2.494 | 1.16× | 1.07× |

Two things limit the tasks. The lag of two chunks between sweeps bounds the speedup by about `n / (4 * block)`, which grows with the order (at `n = 4096` and 256-column blocks, at most ~4 sweeps overlap). Blocks narrow enough to lift that bound make tasks so short that the executor dominates: at `1 × band`, the >= 2× slowdown relative to the semaphore scheme persists under pinned cores (`4.88×` at band 16, where `inline` already takes 2.922 s vs 1.439 s sequential, and `2.22×` at band 32, where `inline` takes 3.165 s). At the default 256-column block width on 4 pinned cores, tasks stay within 1.16×–1.65× of one thread per sweep (1.65× at band 16, 1.39× at band 32). Whether to add the resumable-task fallback is decided separately.

## 8. Memory safety

`dlinalg-flow` has no `unsafe` code.

- **Tiles** are `RwLock<MatMut>`-like cells over disjoint windows, obtained by safe splitting. The executor guarantees that a lock is free when a task starts, so tasks use `try_read` / `try_write`; a failure is a bug and panics. A scheduling bug thus cannot cause a data race.
- **Gang members** claim the tiles they write in the same way, and release them before a barrier.
- **Coordinator-only values.** threadteam runs one shared closure on all participants, so everything it captures must be `Sync`. Open MPI communicators are not `Sync`. A chain keeps its communicator in a `send_wrapper::SendWrapper`, which checks at run time that only the creating thread touches or drops its content. The run holds one reference until all other closures are dropped. The same wrapper carries the outer closure to the leader.
- **Communicators are reused.** `MPI_Comm_dup` synchronizes its members several times, which dominated small problems. The grid therefore keeps the duplicates behind its chains and lends them to later runs. One agreement per call covers the number of pipelines, local setup errors and which duplicates are idle on every rank. A duplicate is idle once its chain is dropped and every request started on it has completed. This is safe after a completed run: every message has been received, and collectives start in the order of the chain. A cancelled run drops its chains while unwinding, and the grid discards those communicators.
- **Buffers in flight** are owned by the operation. Buffers of gang members move to the coordinator and back, without copying. For tiles, the first version copies into an owned contiguous buffer. Lending a tile directly to MPI is a later optimization, and its `unsafe` belongs to the MPI adapter of the solver.

The adapter must not free a buffer before its request has completed, also when an error occurs.

## 9. Threads

- `run` takes `&mut Exec` and opens one team scope, inside which threadteam guarantees that all participants run at the same time.
- The caller must be on the thread that initialized MPI.
- The pool is occupied while `run` is active. Other work on it waits or runs serially.
- **Serial mode** is used on request, for a budget of one, and when threadteam refuses the team. Communications are started and tested without waiting. Computations (tasks, expansions and gangs, the latter with one member on the coordinator) finish before their submission returns, testing all requests meanwhile; this is safe by A1, because everything such a computation waits for was submitted earlier. Ranks in serial and parallel mode can work together, because the order per chain is the same. A refused team is reported in the statistics, since it is slow.
- Placement follows threadteam. The coordinator is the leader and is pinned like it.
- Idle workers spin briefly and then sleep. The coordinator polls, yielding in between, while requests are active or a gang runs, and sleeps otherwise.

## 10. Errors

- **Numerical failures are values.** A matrix that is not positive definite sets an `info` datum; the kernel finishes, the remaining tasks run, and `info` is combined across ranks at the end. All ranks then return the same result.
- **Everything else is fatal when several ranks take part.** After a panic or an MPI error the other ranks may wait forever in a collective, and a started collective cannot be cancelled. With `Options::multi_rank` the executor calls a user-supplied `Options::on_fatal`, by default an abort. It runs on the coordinator, the only thread allowed to call MPI, before anything in flight is dropped. It must not return, and with MPI it calls `MPI_Abort`. A panic on a worker reaches it at the coordinator's next step.
- **With one rank,** a panic or a `Fatal` error cancels the remaining tasks, releases gang barriers and waiting members, drops what is in flight, joins all workers, and is then resumed. A gang member that sees `Cancelled` returns.

## 11. Queue

First version: one lock protects the dependency state and three ready lanes: expansions, high-priority normal tasks, and normal-priority normal tasks, in that order. With tiles of 256, a task takes roughly 0.5 to 1 ms (assuming 35 to 70 GFlop/s per core), so 64 cores would issue at most about 130,000 tasks per second. Bulge chasing has much shorter tasks and is the critical case. Per-worker queues are added only if measurements require them.

## 12. Tests and phases

1. **Core**: normal tasks and expansions. Random programs compared with serial execution; model checking (loom) of the access order; panics release everything.
2. **Communication and gangs**: a fake `Pending` completing in unfavourable orders; several simulated ranks in one process; the search of 6.4 extended to expansions, G4 and G5.
3. **Real MPI**: 2 to 6 ranks, serial and parallel mode mixed.
4. **Distributed Cholesky** on process grids 1x1, 2x2 and 2x3: factors bitwise equal between modes and between runs; residual at rounding level.
5. **Bulge chasing** by section 7, as the test of overhead.
6. **Measurements**: time per empty task; delay of a gang's request to the coordinator; dedicated coordinator against a computing one; tile size below which overhead exceeds 5 %.

Each phase uses small fixed-seed cases and exact checks where section 5 allows it.

Empty-task timing was measured at `fc64705d` ([PR #18 timing comment](https://github.com/tensor4all/dlinalg-rs/pull/18#issuecomment-8001848403), jobs 1740–1747). Each cell ran 100,000 empty tasks with seed 42, one untimed warmup and five timed repeats. The measurement host was a Ryzen AI MAX+ 395 (`nproc=16`, SMT off, `performance` governor, `boost=0`). The binary was built on a separate host and run with `sbatch -p perf --exclusive`, one cell per job.

| Cell | Median (ns/task) |
|---|---:|
| serial-1t | 350.122 |
| parallel-2t | 851.924 |
| parallel-4t | 1161.410 |
| parallel-8t | 2070.690 |
| serial-1t-expand | 797.150 |
| parallel-2t-expand | 1968.372 |
| parallel-4t-expand | 3648.200 |
| parallel-8t-expand | 5815.340 |

The [second campaign](https://github.com/tensor4all/dlinalg-rs/pull/18#issuecomment-8002484254) (jobs 1749–1756) repeated the measurement at the same commit and agreed within 0.2–3.3% per cell. Empty-task cost rises with thread count due to coordinator hand-off, and expansions cost about 2.3–2.8× as much as normal tasks at the same thread count, except at four threads where they cost about 3.1× as much.

Gang-request timing was measured at `328a3f8` on a 16-core Zen5 host (Ryzen AI MAX+ 395), SMT off, performance governor, boost 0, maximum frequency 3000 MHz. Each cell ran 100,000 requests with seed 42, one untimed warmup and five timed repeats. Observer CPUs were 8–15.

| Cell | Slurm job | Measured CPUs | Gang width | Median start (ns/request) | Median round trip (ns/request) |
|---|---:|---|---:|---:|---:|
| gang-2t | 1778 | 0–1 | 1 | 578.094 | 3090.277 |
| gang-4t | 1779 | 0–3 | 3 | 529.964 | 2868.322 |
| gang-8t | 1780 | 0–7 | 7 | 487.858 | 2962.991 |

## 13. Open questions

1. Is losing one core acceptable with few cores per rank? `Options::coordinator_tasks` now lets the coordinator run normal tasks as well, and never a gang member; the measurement will decide whether it should be the default. The rules of section 6 stay valid as long as its tasks terminate.
2. Section 7 does not reach the speed of the semaphore version at narrow bands. Is a resumable task or a cheaper queue worth it there?
3. How much does copying tiles for communication cost?
