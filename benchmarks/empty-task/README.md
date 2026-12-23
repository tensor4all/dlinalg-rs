# `dlinalg-flow` empty-task benchmark campaign

Measures wall-clock nanoseconds per empty `dlinalg-flow` task per mode on `evo2`
(`EVO-X2`, `evo2-zen5-16c-smt-off`: 16 physical cores, SMT off, `amd-pstate-epp`,
`performance` governor, `boost=0`, 3.0 GHz cap).

## Protocol

- Workload: 100,000 empty tasks per repeat, deterministic seed 42, after 1 untimed
  warmup per mode, 5 timed repeats, reporting median and min–max.
- Build on `evo` (never on `evo2`), then submit with `--prebuilt`.
- One cell per `--exclusive` Slurm job in partition `perf`, launched via
  `ssh evo2 'sbatch -p perf --exclusive ...'`.
- Each cell runs a fail-closed CPU-frequency and power check before and after
  measurement without modifying host settings, pins the batch shell to observer
  CPUs (`8-15`), and runs the binary through `srun --ntasks=1 --cpus-per-task=<N> --exact`
  with an in-step `Cpus_allowed_list` check. `MIN_FREQ_KHZ` is the campaign's
  minimum-frequency assumption (2,850,000 kHz for this profile). The recorder
  logs it alongside pre/post `scaling_cur_freq` samples but does not enforce
  the floor or measure frequency during the timed interval.
- Raw rows are copied back to `~/work/dlinalg-empty-task/` on `evo` only after
  the cell finishes (never stored under a worker slot directory).

## Usage (from `evo`)

```bash
# Use Cargo's reported executable path (under target/release/build on Cargo 1.100).
BIN=$(set -o pipefail; cargo build --locked --release -p dlinalg-flow --bench empty_task --message-format=json |
  jq -er 'select(.reason == "compiler-artifact" and .target.name == "empty_task" and .executable != null) | .executable') || exit 1

# Dry run (resolves paths, verifies SHA-256 and ldd on evo2, prints exact sbatch line)
python3 benchmarks/empty-task/submit.py --cell serial-1t --prebuilt "$BIN" --dry-run

# Submit one cell
python3 benchmarks/empty-task/submit.py --cell serial-1t --prebuilt "$BIN"
```
