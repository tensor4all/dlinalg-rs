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

With Open MPI, add `--oversubscribe` after `mpiexec` if fewer than six slots are available. The Cholesky test runs the same way with `--test mpi_cholesky`, the test of the triangular solve and the reduction to standard form with `--test mpi_gen_to_std`, the reduction to band test with `--test mpi_band_reduction`, the band to tridiagonal test with `--test mpi_band_to_tridiag`, the tridiagonal eigensolver test with `--test mpi_tridiag_solver`, the back transformation test with `--test mpi_back_transformation`, the eigensolver test with `--test mpi_eigensolver`, the benchmark-program test with `--test mpi_benchmark` and the products of distributed matrices and the sphaira use case with `--test mpi_multiplication`, each on 1, 4 or 6 ranks.

## Eigensolver benchmark

`dlinalg/benches/eigensolver.rs` measures every stage of the eigensolver and the full standard and generalized solvers. It must be built with the `mpi` feature and launched collectively, for example:

```sh
cargo build --locked --release -p dlinalg --features mpi --bench eigensolver
exe=$(find target/release/deps -maxdepth 1 -name 'eigensolver-*' ! -name '*.d' | head -n 1)
mpiexec -n 4 "$exe" \
  --stage band_to_tridiagonal --n 512 --tile 64 --band 16 --chunk 64 \
  --coordinator dedicated --threads 2 --repeats 3 --out records.jsonl
```

The stages are listed by `--help`. Every JSON line carries the matrix size, scalar type, tile size, distribution block size, effective band width, bulge-chasing block widths, coordinator mode, ranks per node, thread count, world size, process grid, hardware facts, CPU-frequency state, compiler/MPI versions and locked dependency versions that produced that number. `--coordinator short-tasks` lets the coordinator run normal tasks as well (never a gang member). `--stage thread_per_sweep` is the one-thread-per-sweep variant of band to tridiagonal and requires one rank; its timing includes building its column blocks. Use `--serial` for the inline sequential baseline.

## External solver comparison

`benchmarks/external-eigensolver/` contains the prepared comparison with an
external ScaLAPACK build: a separately compiled MPI driver that solves the same
standard and generalized Hermitian eigenproblems with the same distribution and
record format, a build script pinned to ScaLAPACK 2.2.0 and LAPACK 3.12.0, and a
runner that checks the shared settings/hardware record and eigenvalue sums. It
is not part of the Cargo workspace build, and CI only runs the harness tests
that need no external libraries; see
[benchmarks/external-eigensolver/README.md](benchmarks/external-eigensolver/README.md).
