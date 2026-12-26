# dlinalg-rs
Distributed dense linear algebra in Rust. This project is building tiled Cholesky and Hermitian eigensolvers over MPI and threadteam. The task executor, the distributed matrix primitives, the distributed Cholesky factorization (lower triangle), the triangular solve with `L^H`, the reduction of a generalized eigenproblem to standard form, the reduction to band form, the reduction of the band to tridiagonal form, the divide and conquer eigensolver for tridiagonal matrices, the back transformations of eigenvectors for both reductions, the products of distributed matrices, and the standard and generalized Hermitian eigensolvers are implemented.

## Origin

`dlinalg` is the home of the planned CPU-only port of [DLA-Future](https://github.com/eth-cscs/DLA-Future/tree/09fe442) and carries its BSD-3-Clause license. `dlinalg-flow` is a separate, MPI-free task executor designed for this project and dual-licensed under MIT or Apache-2.0.

## MPI tests

On x86-64 Linux with MPI development headers and libclang installed:

```sh
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER='timeout 60s mpiexec -n 6' \
  cargo test --locked -p dlinalg --features mpi --test mpi_smoke --profile ci
```

With Open MPI, add `--oversubscribe` after `mpiexec` if fewer than six slots are available. The Cholesky test runs the same way with `--test mpi_cholesky`, the test of the triangular solve and the reduction to standard form with `--test mpi_gen_to_std`, the reduction to band test with `--test mpi_band_reduction`, the band to tridiagonal test with `--test mpi_band_to_tridiag`, the tridiagonal eigensolver test with `--test mpi_tridiag_solver`, the back transformation test with `--test mpi_back_transformation`, the eigensolver test with `--test mpi_eigensolver` and the products of distributed matrices and the sphaira use case with `--test mpi_multiplication`, each on 1, 4 or 6 ranks.
