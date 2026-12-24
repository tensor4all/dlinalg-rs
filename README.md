# dlinalg-rs
Distributed dense linear algebra in Rust. This project is building tiled Cholesky and Hermitian eigensolvers over MPI and threadteam. The task executor and distributed matrix primitives are implemented; the solvers are planned.

## Origin

`dlinalg` is the home of the planned CPU-only port of [DLA-Future](https://github.com/eth-cscs/DLA-Future/tree/09fe442) and carries its BSD-3-Clause license. `dlinalg-flow` is a separate, MPI-free task executor designed for this project and dual-licensed under MIT or Apache-2.0.

## MPI smoke test

On x86-64 Linux with MPI development headers and libclang installed:

```sh
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER='timeout 60s mpiexec -n 6' \
  cargo test --locked -p dlinalg --features mpi --test mpi_smoke --profile ci
```

With Open MPI, add `--oversubscribe` after `mpiexec` if fewer than six slots are available.
