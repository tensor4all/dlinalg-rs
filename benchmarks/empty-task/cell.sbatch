#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 00:05:00
#
# Single-cell Slurm runner for dlinalg-flow empty-task measurement on evo2.
# Runs a prebuilt binary staged from evo; never builds on evo2 and never mutates
# host settings (governor, boost, kernel).

set -euo pipefail

die() {
    echo "ERROR: $*" >&2
    exit 2
}

[[ -n "${SLURM_JOB_ID:-}" ]] || die "must run inside a Slurm allocation (SLURM_JOB_ID unset)"

for var in \
    CELL_NAME CELL_DIR BINARY_PATH EXPECTED_SHA256 \
    BENCH_MODE BENCH_KIND BENCH_THREADS BENCH_TASKS BENCH_WARMUP BENCH_REPEATS BENCH_SEED BENCH_LIVE_LIMIT \
    MEASURED_CPUS OBSERVER_CPUS \
    EXPECTED_NPROC EXPECTED_SMT_ACTIVE \
    EXPECTED_SCALING_DRIVER EXPECTED_GOVERNOR EXPECTED_BOOST EXPECTED_MAX_FREQ_KHZ MIN_FREQ_KHZ; do
    [[ -n "${!var:-}" ]] || die "missing required environment variable: $var"
done

[[ -d "$CELL_DIR" ]] || die "CELL_DIR does not exist: $CELL_DIR"
[[ -x "$BINARY_PATH" ]] || die "prebuilt binary not executable: $BINARY_PATH"

actual_sha=$(sha256sum "$BINARY_PATH" | awk '{print $1}')
[[ "$actual_sha" == "$EXPECTED_SHA256" ]] || die "binary sha256 mismatch: expected=$EXPECTED_SHA256 actual=$actual_sha"

if ldd "$BINARY_PATH" | grep -q 'not found'; then
    ldd "$BINARY_PATH" >&2
    die "dynamic linker preflight failed for $BINARY_PATH"
fi

check_host() {
    local phase=$1
    local out_json=$2
    python3 - "$phase" "$out_json" <<'PY'
import glob
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

phase, out_json = sys.argv[1], sys.argv[2]

def read_text(path: str) -> str:
    p = Path(path)
    return p.read_text().strip() if p.is_file() else "missing"

hostname = subprocess.check_output(["hostname", "-s"], text=True).strip()
nproc = int(subprocess.check_output(["nproc", "--all"], text=True).strip())
shell_affinity_cpus = len(os.sched_getaffinity(0))
cpu_model = "unknown"
for line in Path("/proc/cpuinfo").read_text().splitlines():
    if line.startswith("model name"):
        cpu_model = line.split(":", 1)[1].strip()
        break

smt_active = read_text("/sys/devices/system/cpu/smt/active")
boost = read_text("/sys/devices/system/cpu/cpufreq/boost")
l3_domains = sorted({
    Path(p).read_text().strip()
    for p in glob.glob("/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list")
})

policies = sorted(
    glob.glob("/sys/devices/system/cpu/cpufreq/policy*"),
    key=lambda s: int(re.search(r"policy(\d+)$", s).group(1)),
)
drivers = {}
governors = {}
max_freqs = {}
cur_freqs = {}
for pol in policies:
    name = os.path.basename(pol)
    drivers[name] = read_text(f"{pol}/scaling_driver")
    governors[name] = read_text(f"{pol}/scaling_governor")
    max_freqs[name] = read_text(f"{pol}/scaling_max_freq")
    cur_freqs[name] = read_text(f"{pol}/scaling_cur_freq")

expected_hostname = os.environ.get("EXPECTED_HOSTNAME")
expected_nproc = int(os.environ["EXPECTED_NPROC"])
expected_smt = os.environ["EXPECTED_SMT_ACTIVE"]
expected_driver = os.environ["EXPECTED_SCALING_DRIVER"]
expected_governor = os.environ["EXPECTED_GOVERNOR"]
expected_boost = os.environ["EXPECTED_BOOST"]
expected_max_freq = os.environ["EXPECTED_MAX_FREQ_KHZ"]
min_freq_khz = int(os.environ["MIN_FREQ_KHZ"])

failures = []
if expected_hostname and hostname != expected_hostname:
    failures.append(f"hostname={hostname} != {expected_hostname}")
if nproc != expected_nproc:
    failures.append(f"nproc={nproc} != {expected_nproc}")
if smt_active != expected_smt:
    failures.append(f"smt_active={smt_active} != {expected_smt}")
if boost != expected_boost:
    failures.append(f"boost={boost} != {expected_boost}")
if not policies:
    failures.append("no cpufreq policies found")
for name, val in drivers.items():
    if val != expected_driver:
        failures.append(f"{name}/scaling_driver={val} != {expected_driver}")
for name, val in governors.items():
    if val != expected_governor:
        failures.append(f"{name}/scaling_governor={val} != {expected_governor}")
for name, val in max_freqs.items():
    if val != expected_max_freq:
        failures.append(f"{name}/scaling_max_freq={val} != {expected_max_freq}")

record = {
    "phase": phase,
    "slurm_job_id": os.environ["SLURM_JOB_ID"],
    "hostname": hostname,
    "kernel": platform.release(),
    "cpu_model": cpu_model,
    "nproc": nproc,
    "shell_affinity_cpus": shell_affinity_cpus,
    "smt_active": smt_active,
    "l3_domains": l3_domains,
    "scaling_drivers_unique": sorted(set(drivers.values())),
    "scaling_governors_unique": sorted(set(governors.values())),
    "boost": boost,
    "scaling_max_freq_khz_unique": sorted(set(max_freqs.values())),
    "scaling_cur_freq_khz": cur_freqs,
    "min_freq_khz_floor": min_freq_khz,
    "passed": not failures,
    "failures": failures,
}
Path(out_json).write_text(json.dumps(record, indent=2) + "\n")
print(
    f"host_check phase={phase} passed={record['passed']} host={hostname} nproc={nproc} "
    f"smt={smt_active} driver={','.join(record['scaling_drivers_unique'])} "
    f"governor={','.join(record['scaling_governors_unique'])} boost={boost} "
    f"max_freq_khz={','.join(record['scaling_max_freq_khz_unique'])}"
)
if failures:
    print("ERROR: CPU-frequency gate failed: " + "; ".join(failures), file=sys.stderr)
    sys.exit(2)
PY
}

wall_start=$EPOCHREALTIME
check_host pre "$CELL_DIR/host_check_pre.json"

# Move the batch shell off the measured L3 domain onto observer CPUs before launching srun.
taskset -pc "$OBSERVER_CPUS" $$ >/dev/null
echo "observer_shell_pid=$$ observer_cpus=$OBSERVER_CPUS measured_cpus=$MEASURED_CPUS"

unset OMP_NUM_THREADS RAYON_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS

# Launch the benchmark via Slurm's own step allocation (placement: allocated) and verify
# inside the step that Cpus_allowed_list matches MEASURED_CPUS before executing the binary.
step_cmd=(
    srun --ntasks=1 --cpus-per-task="$BENCH_THREADS" --exact
    bash -ceu
    '
    declared=$1
    shift
    actual=$(awk -F: "/^Cpus_allowed_list:/ {gsub(/^[ \t]+|[ \t]+$/, \"\", \$2); print \$2}" /proc/self/status)
    echo "step_affinity declared=${declared} actual=${actual}"
    if [[ "$actual" != "$declared" ]]; then
        echo "ERROR: Slurm step affinity mismatch: declared=${declared} actual=${actual}" >&2
        exit 77
    fi
    exec "$@"
    '
    _ "$MEASURED_CPUS"
    "$BINARY_PATH"
    --mode "$BENCH_MODE"
    --kind "$BENCH_KIND"
    --threads "$BENCH_THREADS"
    --tasks "$BENCH_TASKS"
    --warmup "$BENCH_WARMUP"
    --repeats "$BENCH_REPEATS"
    --seed "$BENCH_SEED"
    --live-limit "$BENCH_LIVE_LIMIT"
    --csv-out "$CELL_DIR/samples.csv"
)

"${step_cmd[@]}" | tee "$CELL_DIR/bench_stdout.txt"
bench_rc=${PIPESTATUS[0]}
[[ "$bench_rc" -eq 0 ]] || exit "$bench_rc"

check_host post "$CELL_DIR/host_check_post.json"
wall_end=$EPOCHREALTIME

python3 - "$CELL_DIR/cell_meta.json" "$wall_start" "$wall_end" "$actual_sha" <<'PY'
import json
import os
import sys
from pathlib import Path

out_path, wall_start, wall_end, sha256 = sys.argv[1:5]
meta = {
    "cell": os.environ["CELL_NAME"],
    "slurm_job_id": os.environ["SLURM_JOB_ID"],
    "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", ""),
    "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST", ""),
    "mode": os.environ["BENCH_MODE"],
    "kind": os.environ["BENCH_KIND"],
    "threads": int(os.environ["BENCH_THREADS"]),
    "tasks": int(os.environ["BENCH_TASKS"]),
    "warmup": int(os.environ["BENCH_WARMUP"]),
    "repeats": int(os.environ["BENCH_REPEATS"]),
    "seed": int(os.environ["BENCH_SEED"]),
    "live_limit": os.environ["BENCH_LIVE_LIMIT"],
    "measured_cpus": os.environ["MEASURED_CPUS"],
    "observer_cpus": os.environ["OBSERVER_CPUS"],
    "binary_path": os.environ["BINARY_PATH"],
    "binary_sha256": sha256,
    "wall_start": float(wall_start),
    "wall_end": float(wall_end),
    "wall_seconds": round(float(wall_end) - float(wall_start), 6),
}
Path(out_path).write_text(json.dumps(meta, indent=2) + "\n")
print(f"cell_complete cell={meta['cell']} job_id={meta['slurm_job_id']} wall_s={meta['wall_seconds']}")
PY
