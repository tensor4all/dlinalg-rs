#!/usr/bin/env python3
"""Run and compare the dlinalg benchmark program with the external ScaLAPACK driver.

The two programs are launched with the same problem, distribution and hardware
settings. Each writes JSON Lines records; this script validates that both
records carry the same settings and hardware facts, compares the eigenvalue
sums, and writes comparison.json. It does not build either program and it does
not run any measurement unless invoked without --dry-run.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time
from typing import Any

STAGES = ("hermitian_eigensolver", "hermitian_generalized_eigensolver")
SCALARS = ("f64", "f32", "c64", "c32")

# Keys written unconditionally by dlinalg/benches/support/mod.rs::write_record.
BASE_KEYS = [
    "record_kind",
    "stage",
    "scalar",
    "n",
    "tile_size",
    "block_size",
    "band_width",
    "bulge_chunk",
    "bulge_distributed",
    "coordinator",
    "serial",
    "threads",
    "world_size",
    "grid_rows",
    "grid_cols",
    "ranks_per_node",
    "repeats",
    "warmup",
    "setup_includes_thread_per_sweep",
    "elapsed_seconds",
    "elapsed_rank0_seconds",
    "setup_seconds",
    "info",
    "value",
    "hostname",
    "kernel",
    "cpu_model",
    "nproc",
    "available_cpus",
    "cpus_allowed",
    "mem_total",
    "governor",
    "scaling_driver",
    "boost",
    "scaling_max_freq_khz",
    "scaling_cur_freq_khz",
    "smt_active",
    "rustc",
    "mpi_library",
    "mpi_version",
    "packages",
    "git_commit",
    "git_dirty",
    "debug_assertions",
    "unix_time_s",
]
SUMMARY_KEYS = ["median_seconds", "min_seconds", "max_seconds", "sample_count"]

# Settings and hardware facts that must agree between the two programs.
MATCH_KEYS = [
    "stage",
    "scalar",
    "n",
    "tile_size",
    "block_size",
    "grid_rows",
    "grid_cols",
    "world_size",
    "ranks_per_node",
    "repeats",
    "warmup",
    "threads",
    "hostname",
    "kernel",
    "cpu_model",
    "mpi_library",
    "mpi_version",
    "governor",
    "scaling_driver",
    "boost",
    "smt_active",
]

HARDWARE_KEYS = [
    "hostname",
    "kernel",
    "cpu_model",
    "nproc",
    "available_cpus",
    "cpus_allowed",
    "mem_total",
    "governor",
    "scaling_driver",
    "boost",
    "scaling_max_freq_khz",
    "scaling_cur_freq_khz",
    "smt_active",
    "mpi_library",
    "mpi_version",
]

SETTING_KEYS = [
    "stage",
    "scalar",
    "n",
    "tile_size",
    "block_size",
    "grid_rows",
    "grid_cols",
    "world_size",
    "ranks_per_node",
    "repeats",
    "warmup",
    "threads",
]


def default_tolerance(scalar: str) -> float:
    return 1e-8 if scalar in ("f64", "c64") else 1e-4


def problem_args(args: argparse.Namespace) -> list[str]:
    result = [
        "--stage",
        args.stage,
        "--n",
        str(args.n),
        "--tile",
        str(args.tile),
        "--scalar",
        args.scalar,
        "--threads",
        str(args.threads),
        "--repeats",
        str(args.repeats),
        "--warmup",
        str(args.warmup),
    ]
    if args.block is not None:
        result += ["--block", str(args.block)]
    if args.grid is not None:
        result += ["--grid", args.grid]
    if args.ranks_per_node is not None:
        result += ["--ranks-per-node", str(args.ranks_per_node)]
    return result


def build_commands(args: argparse.Namespace) -> tuple[list[str], list[str], dict[str, str]]:
    launcher = shlex.split(args.launcher)
    launch = launcher + ["-n", str(args.ranks)] if launcher else []
    out_dir = pathlib.Path(args.out_dir)
    dlinalg_out = str(out_dir / "dlinalg.jsonl")
    external_out = str(out_dir / f"external-{args.backend}.jsonl")
    common = problem_args(args)
    dlinalg_cmd = (
        launch
        + [str(args.dlinalg_binary)]
        + common
        + ["--coordinator", args.coordinator, "--out", dlinalg_out]
    )
    external_cmd = (
        launch
        + [str(args.external_driver)]
        + ["--backend", args.backend]
        + common
        + ["--out", external_out]
    )
    external_env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        external_env[name] = str(args.threads)
    return dlinalg_cmd, external_cmd, external_env


def load_records(path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record is not an object")
            records.append(record)
    return records


def find_summary(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    summaries = [record for record in records if record.get("record_kind") == "summary"]
    if len(summaries) != 1:
        raise ValueError(f"{label}: expected one summary record, found {len(summaries)}")
    summary = summaries[0]
    missing = [key for key in BASE_KEYS + SUMMARY_KEYS if key not in summary]
    if missing:
        raise ValueError(f"{label}: summary misses keys: {', '.join(missing)}")
    return summary


def compare_summaries(
    dlinalg: dict[str, Any], external: dict[str, Any], tolerance: float
) -> dict[str, Any]:
    mismatches = []
    for key in MATCH_KEYS:
        if dlinalg.get(key) != external.get(key):
            mismatches.append(
                {"key": key, "dlinalg": dlinalg.get(key), "external": external.get(key)}
            )
    if external.get("backend") != "scalapack":
        mismatches.append(
            {
                "key": "backend",
                "dlinalg": "dlinalg",
                "external": external.get("backend"),
            }
        )
    external_info = external.get("info")
    info_ok = external_info == 0
    dlinalg_value = dlinalg.get("value")
    external_value = external.get("value")
    if isinstance(dlinalg_value, (int, float)) and isinstance(
        external_value, (int, float)
    ):
        scale = max(1.0, abs(float(dlinalg_value)), abs(float(external_value)))
        value_diff = abs(float(dlinalg_value) - float(external_value))
        value_ok = value_diff <= tolerance * scale
    else:
        value_diff = None
        value_ok = False

    dlinalg_seconds = dlinalg.get("median_seconds", dlinalg.get("elapsed_seconds"))
    external_seconds = external.get("median_seconds", external.get("elapsed_seconds"))
    speedup = None
    if (
        isinstance(dlinalg_seconds, (int, float))
        and isinstance(external_seconds, (int, float))
        and external_seconds > 0
    ):
        speedup = float(dlinalg_seconds) / float(external_seconds)

    return {
        "ok": not mismatches and value_ok and info_ok,
        "settings_mismatches": mismatches,
        "external_info": external_info,
        "info_ok": info_ok,
        "tolerance": tolerance,
        "value_dlinalg": dlinalg_value,
        "value_external": external_value,
        "value_abs_diff": value_diff,
        "value_ok": value_ok,
        "elapsed_dlinalg_seconds": dlinalg_seconds,
        "elapsed_external_seconds": external_seconds,
        "speedup_dlinalg_over_external": speedup,
    }


def write_comparison(
    out_dir: pathlib.Path,
    dlinalg: dict[str, Any],
    external: dict[str, Any],
    comparison: dict[str, Any],
) -> pathlib.Path:
    payload = {
        "settings": {key: dlinalg.get(key) for key in SETTING_KEYS},
        "hardware": {key: dlinalg.get(key) for key in HARDWARE_KEYS},
        "versions": {
            "dlinalg_packages": dlinalg.get("packages"),
            "dlinalg_rustc": dlinalg.get("rustc"),
            "dlinalg_git_commit": dlinalg.get("git_commit"),
            "external_solver": external.get("solver"),
            "external_solver_version": external.get("solver_version"),
            "external_solver_library": external.get("solver_library"),
            "external_lapack_version": external.get("lapack_version"),
            "external_blas_version": external.get("blas_version"),
            "external_compiler": external.get("compiler"),
            "external_packages": external.get("packages"),
            "external_git_commit": external.get("git_commit"),
        },
        "dlinalg": dlinalg,
        "external": external,
        "comparison": comparison,
        "generated_unix_time_s": int(time.time()),
    }
    path = out_dir / "comparison.json"
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare dlinalg's benchmark program with the external ScaLAPACK driver."
    )
    parser.add_argument("--dlinalg-binary", required=True)
    parser.add_argument("--external-driver", required=True)
    parser.add_argument("--launcher", default="mpiexec", help="MPI launcher command")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--backend", default="scalapack", choices=("scalapack",))
    parser.add_argument("--stage", default=STAGES[0], choices=STAGES)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--block", type=int, default=None)
    parser.add_argument("--grid", default=None)
    parser.add_argument("--scalar", default="f64", choices=SCALARS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--ranks-per-node", type=int, default=None)
    parser.add_argument("--coordinator", default="dedicated")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--tolerance", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the two commands and exit without running them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dlinalg_cmd, external_cmd, external_env = build_commands(args)
    if args.dry_run:
        print(f"DLINALG_CMD={shlex.join(dlinalg_cmd)}")
        print(f"EXTERNAL_CMD={shlex.join(external_cmd)}")
        print(
            "EXTERNAL_ENV="
            + " ".join(
                f"{name}={external_env[name]}"
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            )
        )
        return 0

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dlinalg_out = out_dir / "dlinalg.jsonl"
    external_out = out_dir / f"external-{args.backend}.jsonl"

    for label, command, env in (
        ("dlinalg", dlinalg_cmd, None),
        ("external", external_cmd, external_env),
    ):
        completed = subprocess.run(
            command, env=env, timeout=args.timeout, check=False
        )
        if completed.returncode != 0:
            print(
                f"error: {label} command failed with exit {completed.returncode}: "
                f"{shlex.join(command)}",
                file=sys.stderr,
            )
            return completed.returncode or 1

    dlinalg_summary = find_summary(load_records(dlinalg_out), "dlinalg")
    external_summary = find_summary(load_records(external_out), "external")
    tolerance = (
        args.tolerance
        if args.tolerance is not None
        else default_tolerance(args.scalar)
    )
    comparison = compare_summaries(dlinalg_summary, external_summary, tolerance)
    path = write_comparison(out_dir, dlinalg_summary, external_summary, comparison)
    print(
        "dlinalg_s={:.9f} external_s={:.9f} value_diff={} ok={}".format(
            comparison["elapsed_dlinalg_seconds"] or 0.0,
            comparison["elapsed_external_seconds"] or 0.0,
            comparison["value_abs_diff"],
            comparison["ok"],
        )
    )
    print(f"wrote {path}")
    if comparison["settings_mismatches"]:
        return 2
    return 0 if comparison["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
