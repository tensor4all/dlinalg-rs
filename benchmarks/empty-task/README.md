# `dlinalg-flow` empty-task benchmark campaign

Measures wall-clock nanoseconds per empty `dlinalg-flow` task per mode on the
`zen5-16c-smt-off` host profile (16 physical cores, SMT off, `amd-pstate-epp`,
`performance` governor, `boost=0`, 3.0 GHz cap).

## Protocol

- Workload: 100,000 empty tasks per repeat, deterministic seed 42, after 1 untimed
  warmup per mode, 5 timed repeats, reporting median and min–max.
- Build on the submission host, not on the benchmark host, then submit with `--prebuilt`.
- One cell per `--exclusive` Slurm job in partition `perf`. The submitter
  connects over SSH and runs `sbatch` on the benchmark host.
- Each cell runs a fail-closed CPU-frequency and power check before and after
  measurement without modifying host settings, pins the batch shell to observer
  CPUs (`8-15`), and runs the binary through `srun --ntasks=1 --cpus-per-task=<N> --exact`
  with an in-step `Cpus_allowed_list` check. `MIN_FREQ_KHZ` (2,850,000 kHz for
  this profile) is metadata, not a pass/fail threshold. The recorder logs it
  alongside the pre/post `scaling_cur_freq` samples. It does not sample
  frequency during the timed interval.
- The remote staging root (`remote_stage_root`) is `$HOME/work/dlinalg-empty-task/`
  on the benchmark host. Raw rows are copied back only after the cell finishes
  to the local raw root (`local_raw_root`), which defaults to the same path
  under the submission user's home, outside the worker slot directory.

## Usage (from the submission host)

```bash
# Use Cargo's reported executable path (under target/release/build on Cargo 1.100).
BIN=$(set -o pipefail; cargo build --locked --release -p dlinalg-flow --bench empty_task --message-format=json |
  jq -er 'select(.reason == "compiler-artifact" and .target.name == "empty_task" and .executable != null) | .executable') || exit 1

# Set the SSH destination for your Slurm benchmark host.
read -r -p 'Slurm SSH destination: ' DLINALG_SSH_HOST && [[ -n $DLINALG_SSH_HOST ]] || exit 1
export DLINALG_SSH_HOST

# Dry run (resolves paths, checks SHA-256 and ldd remotely, prints the sbatch line)
python3 benchmarks/empty-task/submit.py --cell serial-1t --prebuilt "$BIN" --dry-run

# Submit one cell
python3 benchmarks/empty-task/submit.py --cell serial-1t --prebuilt "$BIN"
```
