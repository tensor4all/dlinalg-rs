#!/usr/bin/env bash
#SBATCH --job-name=dlinalg-eigen
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --exclusive
#
# Single-cell Slurm job script for the #14 eigensolver measurement cells.
# Submit through the command printed by plan.py, which overrides the resource
# directives above for the selected cell:
#
#   sbatch [RESOURCE FLAGS] job.sbatch <cell.json>
#
# The script runs one cell, writes job-metadata.json next to the JSON Lines
# records, and validates the records. It never submits another job.
# For a check without Slurm or a measurement use:
#
#   bash job.sbatch <cell.json> --dry-run

set -euo pipefail

die() {
    echo "ERROR: $*" >&2
    exit 2
}

CELL_SPEC="${1:-}"
[[ -n "$CELL_SPEC" ]] || die "usage: job.sbatch <cell.json> [--dry-run]"
shift
[[ -f "$CELL_SPEC" ]] || die "cell spec does not exist: $CELL_SPEC"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi
[[ $# -eq 0 ]] || die "unexpected arguments: $*"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Slurm copies this script into its spool directory, so SCRIPT_DIR is not
# necessarily the repository's benchmarks/eigensolver-jobs directory. Prefer
# the directory exported by plan.py, then a local checkout next to this script
# (for --dry-run), then the submission directory's repository layout.
SCRIPTS_DIR=""
for candidate in \
    "${DLINALG_JOB_SCRIPTS_DIR:-}" \
    "$SCRIPT_DIR" \
    "${SLURM_SUBMIT_DIR:+${SLURM_SUBMIT_DIR}/benchmarks/eigensolver-jobs}"; do
    if [[ -n "$candidate" && -f "$candidate/run_cell.py" ]]; then
        SCRIPTS_DIR="$candidate"
        break
    fi
done
[[ -n "$SCRIPTS_DIR" ]] || die \
    "cannot find run_cell.py; set DLINALG_JOB_SCRIPTS_DIR or submit from the repository root"

if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -n "${SLURM_JOB_ID:-}" ]] || die \
        "must run inside a Slurm allocation (SLURM_JOB_ID unset); use --dry-run to check without Slurm"
fi

args=(--cell "$CELL_SPEC")
if [[ "$DRY_RUN" -eq 1 ]]; then
    args+=(--dry-run)
fi
exec python3 "$SCRIPTS_DIR/run_cell.py" "${args[@]}"
