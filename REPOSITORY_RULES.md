# Repository rules

The plan is [issue #1](https://github.com/tensor4all/dlinalg-rs/issues/1); the executor design is in [docs/design/dataflow.md](docs/design/dataflow.md).

- MPI calls run only on the coordinator thread, with `MPI_THREAD_FUNNELED` or better. `dlinalg-flow` has no MPI dependency.
- `unsafe` is denied except in the coordinator-only cell of `dlinalg-flow` and the MPI adapter of `dlinalg`; never use it in algorithms.
- The library does not create a thread pool. Use the caller's threadteam executor.
- Port only the CPU path from DLA-Future at `09fe442`. Skip GPU code, HDF5 dumps and the C API. Ported files retain the ETH Zurich copyright and `SPDX-License-Identifier: BSD-3-Clause`, and identify the source file and commit.
- Support `f32`, `f64`, and their complex counterparts unless stated otherwise. Use `dlinalg-flow` for tasks and colmat for kernels. Kernels inside a task run sequentially.
- Keep tests small, use fixed seeds, and keep total runtime to a few seconds. Distributed numerical tests cover 1×1, 2×2 and 2×3 grids, including a size that is not a multiple of the tile size, a matrix smaller than the grid, and a source rank other than (0, 0). Every MPI test has a time limit.
- “Residual within bound” means a residual relative to the input norm of at most `100 n eps`; use the same bound for loss of orthogonality.
