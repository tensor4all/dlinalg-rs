# External eigensolver comparison harness

Preparation for item 2 of the maintainer decision on
[tensor4all/dlinalg-rs#14](https://github.com/tensor4all/dlinalg-rs/issues/14):
solve the same standard and generalized Hermitian eigenproblems as the
[dlinalg benchmark program](../../dlinalg/benches/eigensolver.rs) with an
external ScaLAPACK build, using the same problem settings, distribution and
hardware/version record.

No measurement has been run yet. The multi-node machine is down until
2027-01-13; the harness, the pinned build script and the tests that do not need
ScaLAPACK are prepared here. Nothing in this directory is built or linked by
the Cargo workspace, and CI does not need ScaLAPACK, LAPACK or MPI Fortran for
the tests below.

## Files

- `driver.c` — MPI driver that fills the same deterministic matrices as
  `dlinalg/benches/support/mod.rs` and solves them with ScaLAPACK, writing JSON
  Lines records with the same keys as the benchmark program.
- `scalapack_wrapper.f90` — small C-callable wrapper around
  `P?SYEVD`/`P?HEEVD` (standard) and `P?SYGVX`/`P?HEGVX` (generalized).
- `generator.c`, `generator.h` — deterministic problem generator and
  block-cyclic mapping shared with `generator_test.c`.
- `generator_test.c` — standalone test of the generator and distribution; no
  MPI or ScaLAPACK needed.
- `build.sh` — detects an existing ScaLAPACK or builds pinned ScaLAPACK and
  LAPACK from tarballs, then compiles the driver into a prefix.
- `run.py` — launches the dlinalg benchmark program and the external driver
  with identical problem flags, checks the shared record fields, compares the
  eigenvalue sums and writes `comparison.json`.
- `test_run.py` — tests of the record schema, dry-run commands, comparison
  logic and `build.sh --dry-run`; no external libraries needed.

## Pinned versions and detection/build

Pinned tarballs (checked by SHA-256 in `build.sh`):

| Component | Version | Source | SHA-256 |
| --- | --- | --- | --- |
| ScaLAPACK | 2.2.0 | `https://github.com/Reference-ScaLAPACK/scalapack/archive/refs/tags/v2.2.0.tar.gz` | `8862fc9673acf5f87a474aaa71cd74ae27e9bbeee475dbd7292cec5b8bcbdcf3` |
| LAPACK (includes BLAS) | 3.12.0 | `https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v3.12.0.tar.gz` | `eac9570f8e0ad6f30ce4b963f4f033f0f643e7c3912fc9ee6cd99120675ad48b` |

`build.sh` first looks for a system ScaLAPACK (`pkg-config`, `ldconfig`, common
library directories, or `SCALAPACK_LIBS`). By default it ignores that and builds
the pinned tarballs into `$HOME/work/dlinalg-external-eigensolver/prefix`; pass
`--system` to use the detected system installation instead (with optional
`SCALAPACK_LIBS`, `LAPACK_LIBS`, `BLAS_LIBS`, `MPICC`, `MPIF90` overrides).
The script records the actual versions, library path, compiler versions and
repository commit in the prefix's `build-info.h`/`build-info.json`, and embeds
them in the driver records.

```sh
# Show detection and planned commands without downloading or building:
benchmarks/external-eigensolver/build.sh --dry-run

# Build the pinned ScaLAPACK/LAPACK and the driver:
benchmarks/external-eigensolver/build.sh

# Or use an installed ScaLAPACK:
benchmarks/external-eigensolver/build.sh --system
```

Build requirements: `curl`, `tar`, `cmake`, `make`, MPI C and Fortran compilers
(`mpicc`, `mpif90`) and a C/Fortran compiler toolchain.

## ELPA

ELPA is LGPL. It is not copied, vendored or linked into this repository, and no
ELPA source is included here. If an ELPA backend is added later, it must likewise
be an external program/library invoked from a separately built driver, never
source copied into this tree. This preparation implements the ScaLAPACK backend
only; the maintainer decision allows "ScaLAPACK or ELPA".

## Records and comparison

Both programs emit JSON Lines with the same record keys (checked by
`test_run.py` against `write_record` in `dlinalg/benches/support/mod.rs`):

- Problem and distribution settings: `stage`, `scalar`, `n`, `tile_size`,
  `block_size`, `grid_rows`, `grid_cols`, `world_size`, `ranks_per_node`,
  `threads`, `repeats`, `warmup`.
- Hardware and versions: `hostname`, `kernel`, `cpu_model`, `nproc`,
  `available_cpus`, `cpus_allowed`, `mem_total`, `governor`, `scaling_driver`,
  `boost`, `scaling_max_freq_khz`, `scaling_cur_freq_khz`, `smt_active`,
  `mpi_library`, `mpi_version`, `packages`, `git_commit`, `git_dirty`.
- Timing and result: `elapsed_seconds`, `elapsed_rank0_seconds`,
  `setup_seconds`, `median_seconds`, `min_seconds`, `max_seconds`,
  `sample_count`, `info`, `value` (sum of eigenvalues).

External records add `backend`, `solver`, `solver_version`, `solver_library`,
`lapack_version`, `blas_version` and `compiler`. The dlinalg-only fields
`band_width`, `bulge_chunk`, `bulge_distributed` are `null`, `coordinator` is
`"none"`, and `rustc` is `"n/a"` (the external compiler is in `compiler`). The
runner requires all shared settings and hardware/MPI fields to match, and checks
that the eigenvalue sums agree within `1e-8` for `f64`/`c64` and `1e-4` for
`f32`/`c32` (override with `--tolerance`).

## Running

```sh
# The dlinalg binary is the `--features mpi --bench eigensolver` build.
# Dry run: print both mpiexec commands and the external thread environment:
python3 benchmarks/external-eigensolver/run.py \
  --dlinalg-binary target/release/deps/eigensolver-<hash> \
  --external-driver "$HOME/work/dlinalg-external-eigensolver/prefix/bin/dlinalg-external-scalapack" \
  --launcher "mpiexec --oversubscribe" --ranks 4 --grid 2x2 \
  --stage hermitian_eigensolver --n 512 --tile 64 --scalar f64 \
  --threads 2 --repeats 3 --out-dir /tmp/comparison --dry-run

# Run the comparison (no measurement is run during preparation):
python3 benchmarks/external-eigensolver/run.py \
  --dlinalg-binary target/release/deps/eigensolver-<hash> \
  --external-driver "$HOME/work/dlinalg-external-eigensolver/prefix/bin/dlinalg-external-scalapack" \
  --launcher "mpiexec --oversubscribe" --ranks 4 --grid 2x2 \
  --stage hermitian_eigensolver --n 512 --tile 64 --scalar f64 \
  --threads 2 --repeats 3 --out-dir /tmp/comparison
```

`run.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS`
to `--threads` for the external driver. The benchmark program takes `--threads`
as its threadteam participant count. Both are recorded as `threads`.

## Tests without external libraries

```sh
cc -O2 -std=c11 -Wall -Wextra \
  benchmarks/external-eigensolver/generator_test.c \
  benchmarks/external-eigensolver/generator.c -lm -o /tmp/generator_test
/tmp/generator_test

python3 -m unittest discover -s benchmarks/external-eigensolver -p 'test_*.py'
```

The driver and Fortran wrapper can be syntax-checked without ScaLAPACK:

```sh
mpicc -O2 -std=c11 -DNDEBUG -Wall -Wextra \
  -Ibenchmarks/external-eigensolver -c benchmarks/external-eigensolver/driver.c -o /tmp/driver.o
mpicc -O2 -std=c11 -DNDEBUG -Wall -Wextra \
  -Ibenchmarks/external-eigensolver -c benchmarks/external-eigensolver/generator.c -o /tmp/generator.o
mpif90 -O2 -J /tmp -c benchmarks/external-eigensolver/scalapack_wrapper.f90 -o /tmp/wrapper.o
```

## Limitations

- Only the full standard and generalized eigensolver stages are compared; the
  internal band-reduction stages are not exposed by ScaLAPACK.
- Reference ScaLAPACK 2.2.0 has no `P?SYGVD`/`P?HEGVD` divide-and-conquer
  generalized driver, so the generalized problem uses `P?SYGVX`/`P?HEGVX`
  (expert driver). Its timing includes the Cholesky factorization of B,
  transformation to standard form and back-transformation, like dlinalg's full
  generalized solver, but its eigensolver kernel is not divide-and-conquer;
  generalized timings are therefore not a like-for-like kernel comparison.
- The external driver uses the same block size (`--block`, default `--tile`) and
  process grid as dlinalg; ScaLAPACK has no band width or coordinator mode, so
  those fields are `null`/`"none"` in its records.
- The pinned LAPACK/BLAS build uses reference BLAS, which is single-threaded;
  `--threads` is still recorded and the thread environment variables are set
  so a system BLAS can use them with `--system`.
- No measurement, tuning or job submission is part of this preparation.
