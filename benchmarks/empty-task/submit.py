#!/usr/bin/env python3
"""Prebuilt single-cell Slurm submitter for dlinalg-flow empty-task benchmarks.

Runs from evo, stages a prebuilt bench binary (built on evo, never on evo2) and
campaign inputs onto evo2, performs dry-run / link preflight checks, submits
EXACTLY ONE cell via `ssh evo2 'sbatch -p perf --exclusive ...'`, waits natively
with `sbatch --wait` (no polling loops), and copies raw rows back to
`~/work/dlinalg-empty-task/` on evo after the cell finishes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys
from typing import Any

import yaml

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_CAMPAIGN = SCRIPT_DIR / "campaign.yaml"
DEFAULT_SBATCH = SCRIPT_DIR / "cell.sbatch"
DEFAULT_OUT_DIR = pathlib.Path.home() / "work" / "dlinalg-empty-task"


def die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def run_cmd(argv: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(argv, text=True, capture_output=True)
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        die(f"command failed ({' '.join(argv)}): {detail}", code=proc.returncode or 1)
    return proc


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo: pathlib.Path) -> dict[str, Any]:
    commit = run_cmd(["git", "-C", str(repo), "rev-parse", "HEAD"]).stdout.strip()
    branch = run_cmd(
        ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"]
    ).stdout.strip()
    dirty = bool(
        run_cmd(["git", "-C", str(repo), "status", "--porcelain"]).stdout.strip()
    )
    return {"commit": commit, "branch": branch, "dirty": dirty}


def check_not_in_slot(path: pathlib.Path) -> None:
    resolved = str(path.resolve())
    if "/projects/workers/" in resolved:
        die(
            f"--out-dir must not live under a worker slot directory ({resolved}); "
            f"use ~/work/dlinalg-empty-task"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Submit one prebuilt dlinalg-flow empty-task cell to evo2 Slurm."
    )
    ap.add_argument(
        "--cell",
        required=True,
        help="Single cell name declared in campaign.yaml (e.g. serial-1t).",
    )
    ap.add_argument(
        "--prebuilt",
        required=True,
        type=pathlib.Path,
        help="Path to the prebuilt empty_task binary built on evo (no build on evo2).",
    )
    ap.add_argument(
        "--campaign",
        type=pathlib.Path,
        default=DEFAULT_CAMPAIGN,
        help=f"Path to campaign.yaml (default: {DEFAULT_CAMPAIGN}).",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help=f"Local raw-row storage root on evo (default: {DEFAULT_OUT_DIR}).",
    )
    ap.add_argument(
        "--run-id",
        default=None,
        help="Run identifier (default: UTC timestamp + short git sha).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve paths, run preflight/link checks, print exact sbatch command, do not submit.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    if "," in args.cell or " " in args.cell:
        die(f"one cell per job: refusing multi-cell specification '{args.cell}'")

    campaign_path = args.campaign.resolve()
    sbatch_local = DEFAULT_SBATCH.resolve()
    binary_local = args.prebuilt.resolve()
    out_root = args.out_dir.expanduser().resolve()

    check_not_in_slot(out_root)

    if not campaign_path.is_file():
        die(f"campaign file not found: {campaign_path}")
    if not sbatch_local.is_file():
        die(f"sbatch script not found: {sbatch_local}")
    if not binary_local.is_file():
        die(f"prebuilt binary not found: {binary_local}")
    if not os.access(binary_local, os.X_OK):
        die(f"prebuilt binary is not executable: {binary_local}")

    # Static syntax check on cell.sbatch before staging.
    run_cmd(["bash", "-n", str(sbatch_local)])

    campaign = yaml.safe_load(campaign_path.read_text())
    cells = campaign.get("cells", {})
    if args.cell not in cells:
        die(f"unknown cell '{args.cell}'; valid cells: {', '.join(sorted(cells))}")
    cell = cells[args.cell]
    meas = campaign["measurement"]
    profile = campaign["host_profile"]
    slurm = campaign["slurm"]

    if not slurm.get("exclusive", False):
        die("campaign slurm.exclusive must be true")
    if slurm.get("partition") != "perf":
        die(f"campaign slurm.partition must be 'perf' (got {slurm.get('partition')!r})")

    repo_meta = git_info(REPO_ROOT)
    bin_sha256 = sha256_file(binary_local)
    run_id = args.run_id or (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"-{repo_meta['commit'][:8]}"
    )

    ssh_host = os.environ.get("DLINALG_SSH_HOST") or profile.get("ssh_host") or "localhost"
    hostname_short = os.environ.get("DLINALG_HOSTNAME_SHORT", profile.get("hostname_short")) or ""
    # Step 1: verify SSH route and remote Slurm versions.
    route_out = run_cmd(
        ["ssh", ssh_host, "hostname -s; sbatch --version; srun --version; printf '%s\n' \"$HOME\""]
    ).stdout.splitlines()
    if len(route_out) < 4:
        die(f"unexpected ssh route response from {ssh_host}: {route_out!r}")
    remote_host, sbatch_ver, srun_ver, remote_home = route_out[:4]
    if hostname_short and remote_host != hostname_short:
        die(f"remote host mismatch: expected {hostname_short}, got {remote_host}")

    # Check perf partition availability.
    sinfo_out = run_cmd(
        ["ssh", ssh_host, "sinfo -p perf -h -o '%P %a %l %D %t %N %c %m'"]
    ).stdout.strip()
    if not sinfo_out:
        die(f"Slurm partition 'perf' not available on {ssh_host}")

    # Resolve remote and local run paths.
    remote_stage_root = pathlib.PurePosixPath(remote_home) / "work" / "dlinalg-empty-task"
    remote_cell_dir = remote_stage_root / run_id / args.cell
    remote_bin = remote_cell_dir / "empty_task"
    remote_sbatch = remote_cell_dir / "cell.sbatch"
    remote_campaign = remote_cell_dir / "campaign.yaml"
    remote_slurm_out = remote_cell_dir / "slurm-%j.out"

    local_cell_dir = out_root / run_id / args.cell

    # Stage prebuilt binary and inputs to evo2 so every path in the sbatch line exists
    # and can be SHA-256 + link-preflight verified on the target host.
    run_cmd(["ssh", ssh_host, f"mkdir -p {shlex.quote(str(remote_cell_dir))}"])
    run_cmd(
        [
            "scp",
            "-q",
            str(binary_local),
            str(sbatch_local),
            str(campaign_path),
            f"{ssh_host}:{remote_cell_dir}/",
        ]
    )
    if binary_local.name != "empty_task":
        run_cmd(
            [
                "ssh",
                ssh_host,
                f"mv {shlex.quote(str(remote_cell_dir / binary_local.name))} {shlex.quote(str(remote_bin))}",
            ]
        )
    run_cmd(
        [
            "ssh",
            ssh_host,
            f"chmod +x {shlex.quote(str(remote_bin))} {shlex.quote(str(remote_sbatch))}",
        ]
    )

    # Verify staged SHA-256 and run link preflight (`ldd`) + `bash -n` on evo2.
    remote_sha = run_cmd(
        ["ssh", ssh_host, f"sha256sum {shlex.quote(str(remote_bin))}"]
    ).stdout.split()[0]
    if remote_sha != bin_sha256:
        die(f"staged binary SHA-256 mismatch: local={bin_sha256} remote={remote_sha}")

    ldd_proc = run_cmd(["ssh", ssh_host, f"ldd {shlex.quote(str(remote_bin))}"])
    if "not found" in ldd_proc.stdout:
        die(f"remote link preflight failed on {ssh_host}:\n{ldd_proc.stdout}")
    run_cmd(["ssh", ssh_host, f"bash -n {shlex.quote(str(remote_sbatch))}"])

    export_env = {
        "CELL_NAME": args.cell,
        "CELL_DIR": str(remote_cell_dir),
        "BINARY_PATH": str(remote_bin),
        "EXPECTED_SHA256": bin_sha256,
        "BENCH_MODE": str(cell["mode"]),
        "BENCH_KIND": str(cell["kind"]),
        "BENCH_THREADS": str(cell["threads"]),
        "BENCH_TASKS": str(meas["tasks"]),
        "BENCH_WARMUP": str(meas["warmup"]),
        "BENCH_REPEATS": str(meas["repeats"]),
        "BENCH_SEED": str(meas["seed"]),
        "BENCH_LIVE_LIMIT": str(meas["live_limit"]),
        "MEASURED_CPUS": str(cell["measured_cpus"]),
        "OBSERVER_CPUS": str(cell["observer_cpus"]),
        "EXPECTED_HOSTNAME": hostname_short,
        "EXPECTED_NPROC": str(profile["expected_nproc"]),
        "EXPECTED_SMT_ACTIVE": str(profile["expected_smt_active"]),
        "EXPECTED_SCALING_DRIVER": str(profile["expected_scaling_driver"]),
        "EXPECTED_GOVERNOR": str(profile["expected_governor"]),
        "EXPECTED_BOOST": str(profile["expected_boost"]),
        "EXPECTED_MAX_FREQ_KHZ": str(profile["expected_max_freq_khz"]),
        "MIN_FREQ_KHZ": str(profile["min_freq_khz"]),
    }
    export_arg = "ALL," + ",".join(f"{k}={v}" for k, v in export_env.items())

    sbatch_argv = [
        "sbatch",
        "-p",
        str(slurm["partition"]),
        "--exclusive",
        "-N",
        str(slurm["nodes"]),
        "-n",
        str(slurm["ntasks"]),
        "-c",
        str(slurm["cpus_per_task"]),
        "-t",
        str(slurm["time_limit"]),
        "-J",
        f"dlinalg-{args.cell}",
        "-D",
        str(remote_cell_dir),
        "-o",
        str(remote_slurm_out),
        "--parsable",
        "--wait",
        f"--export={export_arg}",
        str(remote_sbatch),
    ]
    remote_sbatch_cmd = " ".join(shlex.quote(tok) for tok in sbatch_argv)
    exact_ssh_line = f"ssh {shlex.quote(ssh_host)} {shlex.quote(remote_sbatch_cmd)}"

    print("=== dlinalg-empty-task preflight ===")
    print(f"repo_branch={repo_meta['branch']}")
    print(f"repo_commit={repo_meta['commit']}")
    print(f"repo_dirty={repo_meta['dirty']}")
    print(f"run_id={run_id}")
    print(f"cell={args.cell}")
    print(f"local_campaign={campaign_path}")
    print(f"local_sbatch={sbatch_local}")
    print(f"local_prebuilt={binary_local}")
    print(f"local_out_dir={local_cell_dir}")
    print(f"binary_sha256={bin_sha256}")
    print(f"remote_host={remote_host}")
    print(f"remote_sbatch_version={sbatch_ver}")
    print(f"remote_srun_version={srun_ver}")
    print(f"remote_sinfo_perf={sinfo_out}")
    print(f"remote_cell_dir={remote_cell_dir}")
    print(f"remote_binary={remote_bin}")
    print(f"remote_sbatch={remote_sbatch}")
    print(f"remote_campaign={remote_campaign}")
    print("remote_ldd:")
    for line in ldd_proc.stdout.strip().splitlines():
        print(f"  {line.strip()}")
    print(f"exact_sbatch_command={exact_ssh_line}")

    if args.dry_run:
        print("DRY RUN OK: no Slurm job submitted.")
        return 0

    # Real submission: sbatch --parsable --wait submits and blocks natively until completion.
    submit_proc = subprocess.run(
        ["ssh", ssh_host, remote_sbatch_cmd],
        text=True,
        capture_output=True,
    )
    stdout_lines = [ln.strip() for ln in submit_proc.stdout.splitlines() if ln.strip()]
    job_id = stdout_lines[0].split(";")[0] if stdout_lines else ""
    if not job_id.isdigit():
        die(
            f"submission failed or returned invalid job id (rc={submit_proc.returncode}): "
            f"stdout={submit_proc.stdout!r} stderr={submit_proc.stderr!r}",
            code=submit_proc.returncode or 1,
        )

    # Query Slurm job state once after completion.
    scontrol_proc = run_cmd(
        ["ssh", ssh_host, f"scontrol show job {shlex.quote(job_id)}"], check=False
    )

    # Copy raw rows and logs back to evo only after the cell finishes.
    local_cell_dir.mkdir(parents=True, exist_ok=True)
    (local_cell_dir / "slurm_job_state.txt").write_text(scontrol_proc.stdout)
    (local_cell_dir / "submit_meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "cell": args.cell,
                "job_id": job_id,
                "sbatch_wait_exit_code": submit_proc.returncode,
                "repo": repo_meta,
                "binary_local": str(binary_local),
                "binary_sha256": bin_sha256,
                "remote_cell_dir": str(remote_cell_dir),
                "exact_sbatch_command": exact_ssh_line,
            },
            indent=2,
        )
        + "\n"
    )

    remote_files = [
        f"slurm-{job_id}.out",
        "samples.csv",
        "bench_stdout.txt",
        "host_check_pre.json",
        "host_check_post.json",
        "cell_meta.json",
        "campaign.yaml",
    ]
    for name in remote_files:
        src = f"{ssh_host}:{remote_cell_dir / name}"
        subprocess.run(["scp", "-q", src, str(local_cell_dir / name)], check=False)

    print("=== cell result ===")
    print(f"job_id={job_id}")
    print(f"sbatch_wait_exit_code={submit_proc.returncode}")
    print(f"local_raw_dir={local_cell_dir}")
    slurm_log = local_cell_dir / f"slurm-{job_id}.out"
    if slurm_log.is_file():
        print("--- slurm log ---")
        print(slurm_log.read_text().rstrip())
    if submit_proc.returncode != 0:
        print(
            f"ERROR: cell {args.cell} (job {job_id}) exited with code {submit_proc.returncode}",
            file=sys.stderr,
        )
        return submit_proc.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
