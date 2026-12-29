# Eigensolver measurement job scripts

Slurm job scripts and a dry-run plan for the measurement cells of
[tensor4all/dlinalg-rs#14](https://github.com/tensor4all/dlinalg-rs/issues/14):
the stage/full-solver benchmark program from PR #41 and the external ScaLAPACK
comparison from PR #42. This is part 3 of the maintainer decision of
2026-12-28.

The multi-node machine is down until 2027-01-13. Nothing here submits a job or
runs a measurement during preparation; the scripts only generate and check
commands. No performance numbers have been measured or recorded yet. Never
submit these jobs to any shared cluster or shared host; they are for the dedicated
multi-node machine once it is available.

## Files

- `plan.py` — defines the ordered measurement steps and cells, validates every
  cell against the benchmark's own flag rules, computes the node-hour upper
  bound from wall-time limits, and prints/materializes the exact `sbatch`
  commands. It never submits.
- `job.sbatch` — generic Slurm script for one cell. It checks the cell spec,
  runs `run_cell.py`, writes `job-metadata.json` next to the JSON Lines records
  and validates the result records. It supports `--dry-run` without Slurm.
- `run_cell.py` — builds the `srun`/`mpiexec` command for either program,
  supports `--dry-run`, records host/hardware/versions/Slurm facts, and checks
  that every result record carries the expected settings, host, hardware and
  version fields.
- `test_jobs.py` — tests needing no Slurm, ScaLAPACK or MPI: plan validation,
  parameter/command generation, node-hour arithmetic, `bash -n`, dry runs and a
  fake-binary execution of both programs.

## Settings covered

The plan includes the settings named in the maintainer decision:

- **Strong scaling** of every collective stage and both full solvers at
  `n = 512, 1024, 2048`, with 4 ranks on one node, 4 ranks on two nodes, 2 ranks
  on two nodes (one rank per node), and 8 ranks on two nodes (4 ranks per node).
- **Tile size** `32, 64, 128, 256` for `reduction_to_band`,
  `band_to_tridiagonal`, and both full solvers.
- **Band width** `16, 32, 64, 128` and **bulge-chasing block width** (chunk)
  `16, 32, 64, 128, 256, 512`, plus the `thread_per_sweep` variant at all four
  band widths.
- **Coordinator** `dedicated` against `short-tasks`, including 4 and 8 threads
  per rank (with 2 ranks on one node and 4 ranks on one node).
- **Scalars** `f64`, `f32`, `c64`, `c32` for both full solvers.
- **External ScaLAPACK comparison** for both full solvers with identical
  problem/distribution settings, including scaling, tile/block size and scalar
  coverage.

Each cell records its settings, scalar, matrix size, tile/block size, effective
band and bulge block widths, coordinator mode, ranks per node, world size and
grid in the benchmark JSON Lines records themselves. Host facts, CPU-frequency
state, compiler/MPI versions and locked package versions are in the same
records; the external records add the ScaLAPACK/LAPACK/BLAS versions and
compiler. `job-metadata.json` adds the Slurm job id/nodelist, binary SHA-256,
git state and the exact commands.

## Dry run and smoke first

Build the two programs outside the compute allocation (for example on the
submission host), then stage them on a shared filesystem visible to the compute
nodes. Do not put results inside the worker slot directory.

```sh
# dlinalg benchmark binary (PR #41)
cargo build --locked --release -p dlinalg --features mpi --bench eigensolver
DLINALG_BINARY=$(find target/release/deps -maxdepth 1 -name 'eigensolver-*' ! -name '*.d' | head -n 1)

# external ScaLAPACK driver (PR #42); see benchmarks/external-eigensolver/README.md
benchmarks/external-eigensolver/build.sh --prefix "$HOME/work/dlinalg-external-eigensolver/prefix"
DLINALG_EXTERNAL_DRIVER="$HOME/work/dlinalg-external-eigensolver/prefix/bin/dlinalg-external-scalapack"
export DLINALG_BINARY DLINALG_EXTERNAL_DRIVER
export DLINALG_OUT_ROOT="$HOME/work/dlinalg-eigensolver-jobs/results"
```

Check the plan and materialize the cell specs without submitting anything:

```sh
# Print estimates and sbatch commands (no files written):
python3 benchmarks/eigensolver-jobs/plan.py --dry-run --steps smoke

# Write cell JSON specs, manifest, estimate and submit commands:
python3 benchmarks/eigensolver-jobs/plan.py --write "$HOME/work/dlinalg-eigensolver-jobs/plan" \
  --steps smoke --partition "$DLINALG_SLURM_PARTITION"

# Check one job script without Slurm or a measurement:
bash benchmarks/eigensolver-jobs/job.sbatch \
  "$HOME/work/dlinalg-eigensolver-jobs/plan/cells/smoke/smoke-dlinalg-band.json" --dry-run
```

The default MPI launcher is
`srun --mpi=pmix --ntasks-per-node={ranks_per_node} --cpus-per-task={threads} --cpu-bind=cores`.
Use `--launcher-template` for another launcher or MPI implementation. Each cell
is requested with `--exclusive` and its own wall-time limit; `--partition` (or
`DLINALG_SLURM_PARTITION`) sets the partition. `plan.py --write` also writes
`submit-commands.txt` with the exact `sbatch` lines.

**Run the `smoke` step first** and inspect its records before submitting any
measurement step. The smoke cells use tiny matrices (`n = 64`) and check that
the binaries, launcher, output paths and record validation work. Only after the
maintainer has seen the plan and estimate should the remaining steps be
submitted, one step at a time.

## Node-hour estimate

`plan.py` computes an **upper bound** as `nodes * walltime` for each cell. These
are safety caps, not predicted runtimes; actual usage will be recorded by the
scheduler after the jobs run. The current plan has 211 cells:

| Step | Cells | Node-hours upper bound |
| --- | ---: | ---: |
| smoke | 3 | 0.583 |
| scaling | 120 | 84.000 |
| tile | 16 | 6.000 |
| band-bulge | 14 | 4.667 |
| coordinator | 18 | 7.500 |
| scalars | 8 | 2.000 |
| external-scaling | 18 | 20.000 |
| external-settings | 14 | 5.000 |
| **total** | **211** | **129.750** |

`python3 benchmarks/eigensolver-jobs/plan.py --json` prints the same estimate
in machine-readable form; `--steps smoke` restricts the plan to selected steps.

## Validation and limitations

`run_cell.py` validates the output before the job is considered successful:

- every record has the shared setting/host/hardware/version fields;
- the summary matches the cell's stage, scalar, size, tile/block, effective
  band/chunk/distributed settings, coordinator, threads, world size, grid,
  ranks per node, repeats and warmup;
- for external cells, `comparison.json` reports `ok: true` with no settings
  mismatch and the shared hardware/version fields.

The current benchmark program does not yet emit separate timings for
communication copies, the queue lock or idle workers; those measurements
remain future work rather than being invented here. The external comparison
covers only the full standard and generalized solvers (ScaLAPACK has no band
stages), and the pinned reference BLAS is single-threaded; see
[`../external-eigensolver/README.md`](../external-eigensolver/README.md).

Tests without Slurm, ScaLAPACK or MPI:

```sh
python3 -m unittest discover -s benchmarks/eigensolver-jobs -p 'test_*.py'
```
