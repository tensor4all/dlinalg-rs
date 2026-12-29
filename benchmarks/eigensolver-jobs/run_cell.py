#!/usr/bin/env python3
"""Run or dry-run one eigensolver measurement cell described by a JSON spec.

The script does not submit Slurm jobs and does not require Slurm for --dry-run.
In a real run it launches the dlinalg benchmark program (PR #41) or the external
ScaLAPACK comparison runner (PR #42), writes job-metadata.json next to the
records, and validates that every result record carries the expected settings,
host facts, hardware facts and versions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shlex
import subprocess
import sys
import time
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
import plan  # noqa: E402

EXTERNAL_RUNNER = REPO_ROOT / "benchmarks" / "external-eigensolver" / "run.py"

# Keys written by dlinalg/benches/support/mod.rs::write_record and driver.c.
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
SETTING_KEYS = [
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
]
REQUIRED_FACTS = [
    "hostname",
    "kernel",
    "cpu_model",
    "nproc",
    "mem_total",
    "governor",
    "scaling_driver",
    "boost",
    "smt_active",
    "rustc",
    "mpi_library",
    "mpi_version",
    "packages",
    "git_commit",
]


def die(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def read_trim(path: str, default: str = "unavailable") -> str:
    try:
        return pathlib.Path(path).read_text().strip()
    except OSError:
        return default


def read_cpu_model() -> str:
    try:
        text = pathlib.Path("/proc/cpuinfo").read_text()
    except OSError:
        return "unavailable"
    for line in text.splitlines():
        if line.lower().startswith("model name") and ":" in line:
            return line.split(":", 1)[1].strip()
    return "unavailable"


def read_boost() -> str:
    boost = read_trim("/sys/devices/system/cpu/cpufreq/boost")
    if boost != "unavailable":
        return boost
    no_turbo = read_trim("/sys/devices/system/cpu/intel_pstate/no_turbo")
    if no_turbo == "0":
        return "1"
    if no_turbo == "1":
        return "0"
    return no_turbo


def host_facts() -> dict[str, Any]:
    return {
        "hostname": platform.node() or "unavailable",
        "kernel": platform.release() or "unavailable",
        "cpu_model": read_cpu_model(),
        "nproc": os.cpu_count() or 0,
        "mem_total": (
            pathlib.Path("/proc/meminfo").read_text().splitlines()[0].strip()
            if pathlib.Path("/proc/meminfo").is_file()
            else "unavailable"
        ),
        "governor": read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor"),
        "scaling_driver": read_trim(
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_driver"
        ),
        "boost": read_boost(),
        "scaling_max_freq_khz": read_trim(
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq"
        ),
        "scaling_cur_freq_khz": read_trim(
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq"
        ),
        "smt_active": read_trim("/sys/devices/system/cpu/smt/active"),
        "cpus_allowed": cpus_allowed(),
        "python": platform.python_version(),
    }


def cpus_allowed() -> str:
    try:
        text = pathlib.Path("/proc/self/status").read_text()
    except OSError:
        return "unavailable"
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split(":", 1)[1].strip()
    return "unavailable"


def command_version(argv: list[str]) -> str:
    try:
        proc = subprocess.run(argv, text=True, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    text = (proc.stdout or proc.stderr).strip().splitlines()
    return text[0].strip() if text else "unavailable"


def git_info(repo: pathlib.Path) -> dict[str, Any]:
    def run(args: list[str]) -> str:
        try:
            return subprocess.run(
                ["git", "-C", str(repo), *args],
                text=True,
                capture_output=True,
                timeout=10,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unavailable"

    status = run(["status", "--porcelain"])
    return {
        "commit": run(["rev-parse", "HEAD"]),
        "branch": run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": None if status == "unavailable" else bool(status),
    }


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_slurm_allocation(cell: dict[str, Any]) -> None:
    """Fail closed when the Slurm allocation does not match the cell resources."""
    if not os.environ.get("SLURM_JOB_ID"):
        return
    resources = cell["resources"]
    expected = {
        "SLURM_JOB_NUM_NODES": resources["nodes"],
        "SLURM_NTASKS": resources["world_size"],
        "SLURM_NTASKS_PER_NODE": resources["ranks_per_node"],
        "SLURM_CPUS_PER_TASK": resources["cpus_per_task"],
    }
    mismatches: list[str] = []
    for name, wanted in expected.items():
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            mismatches.append(f"{name} is unset (expected {wanted})")
            continue
        match = re.match(r"\s*(\d+)", raw)
        if not match:
            mismatches.append(
                f"{name}={raw!r} has no leading integer (expected {wanted})"
            )
            continue
        got = int(match.group(1))
        if got != wanted:
            mismatches.append(f"{name}={raw!r} parsed {got}, expected {wanted}")
    if mismatches:
        die(
            "Slurm allocation does not match the cell resources: "
            + "; ".join(mismatches)
        )


def slurm_facts() -> dict[str, Any]:
    names = [
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_NODELIST",
        "SLURM_JOB_NUM_NODES",
        "SLURM_NTASKS",
        "SLURM_NTASKS_PER_NODE",
        "SLURM_CPUS_PER_TASK",
        "SLURM_SUBMIT_DIR",
        "SLURM_CLUSTER_NAME",
    ]
    return {name: os.environ.get(name) for name in names}


def build_commands(
    cell: dict[str, Any],
    *,
    dlinalg_binary: pathlib.Path,
    external_driver: pathlib.Path | None,
    out_dir: pathlib.Path,
) -> list[tuple[str, list[str], dict[str, str] | None]]:
    settings = cell["settings"]
    resources = cell["resources"]
    resolved = plan.resolve_settings(cell)
    launcher = list(cell["launcher"])
    world_size = resources["world_size"]
    kind = cell["kind"]

    if kind == "dlinalg":
        out_file = out_dir / "records.jsonl"
        command = launcher + [
            "-n",
            str(world_size),
            str(dlinalg_binary),
            "--stage",
            settings["stage"],
            "--n",
            str(settings["n"]),
            "--tile",
            str(settings["tile"]),
            "--scalar",
            settings["scalar"],
            "--threads",
            str(resources["threads"]),
            "--grid",
            f"{resolved['grid_rows']}x{resolved['grid_cols']}",
            "--coordinator",
            settings["coordinator"],
            "--repeats",
            str(settings["repeats"]),
            "--warmup",
            str(settings["warmup"]),
            "--ranks-per-node",
            str(resources["ranks_per_node"]),
            "--out",
            str(out_file),
        ]
        if settings.get("block") is not None:
            command += ["--block", str(settings["block"])]
        if settings.get("band") is not None:
            command += ["--band", str(settings["band"])]
        if settings.get("chunk") is not None:
            command += ["--chunk", str(settings["chunk"])]
        if settings.get("distributed") is not None:
            command += ["--distributed", str(settings["distributed"])]
        if settings.get("serial"):
            command.append("--serial")
        return [("dlinalg", command, None)]

    if external_driver is None:
        die("external cell requires --external-driver or DLINALG_EXTERNAL_DRIVER")
    command = [
        sys.executable,
        str(EXTERNAL_RUNNER),
        "--dlinalg-binary",
        str(dlinalg_binary),
        "--external-driver",
        str(external_driver),
        "--launcher",
        shlex.join(launcher),
        "--ranks",
        str(world_size),
        "--backend",
        "scalapack",
        "--stage",
        settings["stage"],
        "--n",
        str(settings["n"]),
        "--tile",
        str(settings["tile"]),
        "--grid",
        f"{resolved['grid_rows']}x{resolved['grid_cols']}",
        "--scalar",
        settings["scalar"],
        "--threads",
        str(resources["threads"]),
        "--repeats",
        str(settings["repeats"]),
        "--warmup",
        str(settings["warmup"]),
        "--ranks-per-node",
        str(resources["ranks_per_node"]),
        "--coordinator",
        settings["coordinator"],
        "--out-dir",
        str(out_dir),
    ]
    if settings.get("block") is not None:
        command += ["--block", str(settings["block"])]
    return [("external", command, None)]


def check_binary(path: pathlib.Path | None, label: str) -> pathlib.Path:
    if path is None:
        die(f"{label} path is required (use the CLI flag or the matching env variable)")
    if not path.is_file():
        die(f"{label} is not a file: {path}")
    if not os.access(path, os.X_OK):
        die(f"{label} is not executable: {path}")
    return path.resolve()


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


def expected_external_settings(resolved: dict[str, Any]) -> dict[str, Any]:
    expected = dict(resolved)
    expected["coordinator"] = "none"
    expected["band_width"] = None
    expected["bulge_chunk"] = None
    expected["bulge_distributed"] = None
    return expected


def validate_records(
    path: pathlib.Path,
    expected: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{label}: missing records file {path}")
    records = load_records(path)
    if not records:
        raise ValueError(f"{label}: records file is empty: {path}")
    summaries = [record for record in records if record.get("record_kind") == "summary"]
    if len(summaries) != 1:
        raise ValueError(
            f"{label}: expected one summary record, found {len(summaries)}"
        )
    summary = summaries[0]
    missing = [key for key in BASE_KEYS + SUMMARY_KEYS if key not in summary]
    if missing:
        raise ValueError(f"{label}: summary misses keys: {', '.join(missing)}")
    for key in SETTING_KEYS:
        if summary.get(key) != expected[key]:
            raise ValueError(
                f"{label}: setting {key} is {summary.get(key)!r}, expected {expected[key]!r}"
            )
    for key in REQUIRED_FACTS:
        value = summary.get(key)
        if value is None or value == "":
            raise ValueError(f"{label}: missing host/hardware/version fact {key!r}")
    if not isinstance(summary.get("median_seconds"), (int, float)) or not math.isfinite(
        float(summary["median_seconds"])
    ):
        raise ValueError(f"{label}: median_seconds is not a finite number")
    if summary["median_seconds"] < 0:
        raise ValueError(f"{label}: median_seconds is negative")
    if summary.get("sample_count") != expected["repeats"]:
        raise ValueError(
            f"{label}: sample_count {summary.get('sample_count')!r} does not match "
            f"repeats {expected['repeats']}"
        )
    samples = [record for record in records if record.get("record_kind") == "sample"]
    if len(samples) != expected["repeats"]:
        raise ValueError(
            f"{label}: expected {expected['repeats']} sample records, found {len(samples)}"
        )
    for record in records:
        missing_record = [key for key in BASE_KEYS if key not in record]
        if missing_record:
            raise ValueError(
                f"{label}: record misses keys: {', '.join(missing_record)}"
            )
    return {
        "records_path": str(path),
        "sample_count": len(samples),
        "summary": {
            key: summary.get(key)
            for key in (
                "stage",
                "scalar",
                "n",
                "median_seconds",
                "min_seconds",
                "max_seconds",
                "value",
                "info",
                "hostname",
                "cpu_model",
                "mpi_library",
                "git_commit",
            )
        },
    }


def validate_outputs(
    cell: dict[str, Any], resolved: dict[str, Any], out_dir: pathlib.Path
) -> dict[str, Any]:
    if cell["kind"] == "dlinalg":
        return validate_records(out_dir / "records.jsonl", resolved, label="dlinalg")
    comparison_path = out_dir / "comparison.json"
    if not comparison_path.is_file():
        raise ValueError(f"external: missing {comparison_path}")
    comparison = json.loads(comparison_path.read_text())
    comparison_result = comparison.get("comparison", {})
    if comparison_result.get("ok") is not True:
        raise ValueError(
            "external: comparison is not ok: "
            + json.dumps(comparison_result, sort_keys=True)
        )
    if comparison_result.get("settings_mismatches"):
        raise ValueError(
            "external: settings mismatches: "
            + json.dumps(comparison_result["settings_mismatches"], sort_keys=True)
        )
    expected_settings = {
        key: resolved[key]
        for key in (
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
        )
    }
    for key, expected in expected_settings.items():
        actual = comparison.get("settings", {}).get(key)
        if actual != expected:
            raise ValueError(
                f"external: comparison setting {key} is {actual!r}, expected {expected!r}"
            )
    for key in ("hostname", "cpu_model", "kernel", "mpi_library"):
        if not comparison.get("hardware", {}).get(key):
            raise ValueError(f"external: comparison hardware misses {key}")
    for key in (
        "dlinalg_packages",
        "dlinalg_rustc",
        "external_solver_version",
        "external_lapack_version",
        "external_blas_version",
        "external_compiler",
    ):
        if not comparison.get("versions", {}).get(key):
            raise ValueError(f"external: comparison versions misses {key}")
    dlinalg_result = validate_records(
        out_dir / "dlinalg.jsonl", resolved, label="external/dlinalg"
    )
    external_result = validate_records(
        out_dir / "external-scalapack.jsonl",
        expected_external_settings(resolved),
        label="external/scalapack",
    )
    return {
        "comparison_path": str(comparison_path),
        "comparison_ok": True,
        "dlinalg": dlinalg_result,
        "external": external_result,
    }


def build_metadata(
    cell: dict[str, Any],
    resolved: dict[str, Any],
    *,
    out_dir: pathlib.Path,
    commands: list[tuple[str, list[str], dict[str, str] | None]],
    binaries: dict[str, str],
) -> dict[str, Any]:
    return {
        "cell_id": cell["cell_id"],
        "step": cell["step"],
        "kind": cell["kind"],
        "description": cell.get("description", ""),
        "started_unix_time": time.time(),
        "started_iso": dt.datetime.now(dt.timezone.utc).isoformat(),
        "slurm": slurm_facts(),
        "host": host_facts(),
        "versions": {
            "git": git_info(REPO_ROOT),
            "rustc": command_version(["rustc", "--version"]),
            "python": platform.python_version(),
            "srun": command_version(["srun", "--version"]),
            "mpiexec": command_version(["mpiexec", "--version"]),
            "sbatch": command_version(["sbatch", "--version"]),
        },
        "binaries": binaries,
        "resources": cell["resources"],
        "settings": cell["settings"],
        "resolved_settings": resolved,
        "launcher": cell["launcher"],
        "commands": [
            {"label": label, "argv": argv, "env": env}
            for label, argv, env in commands
        ],
        "out_dir": str(out_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or dry-run one eigensolver measurement cell."
    )
    parser.add_argument("--cell", required=True, type=pathlib.Path)
    parser.add_argument(
        "--dlinalg-binary",
        type=pathlib.Path,
        default=os.environ.get("DLINALG_BINARY"),
        help="Prebuilt dlinalg eigensolver benchmark binary.",
    )
    parser.add_argument(
        "--external-driver",
        type=pathlib.Path,
        default=os.environ.get("DLINALG_EXTERNAL_DRIVER"),
        help="Prebuilt external ScaLAPACK driver (external cells only).",
    )
    parser.add_argument(
        "--out-root",
        default=os.environ.get("DLINALG_OUT_ROOT", plan.DEFAULT_OUT_ROOT),
        help="Result root; a cell writes under <out-root>/<step>/<cell_id>.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Exact output directory (default: <out-root>/<step>/<cell_id>).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the commands without creating files or running.",
    )
    parser.add_argument("--timeout", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cell = json.loads(args.cell.read_text())
        resolved = plan.validate_cell(cell)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        die(f"invalid cell spec {args.cell}: {error}")

    if not args.dry_run:
        check_slurm_allocation(cell)

    dlinalg_binary = check_binary(args.dlinalg_binary, "dlinalg benchmark binary")
    external_driver = (
        check_binary(args.external_driver, "external ScaLAPACK driver")
        if cell["kind"] == "external"
        else None
    )
    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        out_root = pathlib.Path(os.path.expandvars(args.out_root)).expanduser()
        out_dir = out_root / cell["step"] / cell["cell_id"]
    if out_dir.resolve().is_relative_to(REPO_ROOT):
        die(
            f"refusing to write results inside the repository checkout: {out_dir}; "
            "use DLINALG_OUT_ROOT outside the checkout"
        )

    commands = build_commands(
        cell,
        dlinalg_binary=dlinalg_binary,
        external_driver=external_driver,
        out_dir=out_dir,
    )
    if args.dry_run:
        print(f"CELL={cell['cell_id']} KIND={cell['kind']} OUT_DIR={out_dir}")
        for label, argv, env in commands:
            print(f"{label.upper()}_CMD={shlex.join(argv)}")
            if env:
                print(f"{label.upper()}_ENV={env}")
        print("DRY RUN OK: no measurement was run and no files were written.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "records.jsonl",
        "dlinalg.jsonl",
        "external-scalapack.jsonl",
        "comparison.json",
        "job-metadata.json",
    ):
        if (out_dir / name).exists():
            die(f"refusing to overwrite existing result {out_dir / name}")

    binaries = {"dlinalg": str(dlinalg_binary), "dlinalg_sha256": sha256_file(dlinalg_binary)}
    if external_driver is not None:
        binaries["external_driver"] = str(external_driver)
        binaries["external_driver_sha256"] = sha256_file(external_driver)
        build_info = external_driver.parent.parent / "build-info.json"
        if build_info.is_file():
            try:
                binaries["external_build_info"] = json.loads(build_info.read_text())
            except json.JSONDecodeError:
                binaries["external_build_info"] = str(build_info)

    metadata = build_metadata(
        cell,
        resolved,
        out_dir=out_dir,
        commands=commands,
        binaries=binaries,
    )
    started = time.monotonic()
    exit_code = 0
    failure: str | None = None
    try:
        for label, argv, env in commands:
            completed = subprocess.run(
                argv,
                env=env,
                timeout=args.timeout,
                check=False,
            )
            exit_code = completed.returncode
            if exit_code != 0:
                failure = f"{label} command exited with {exit_code}"
                break
        if exit_code == 0:
            metadata["validation"] = validate_outputs(cell, resolved, out_dir)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        failure = str(error)
        exit_code = exit_code or 1
    finally:
        metadata["ended_unix_time"] = time.time()
        metadata["ended_iso"] = dt.datetime.now(dt.timezone.utc).isoformat()
        metadata["duration_seconds"] = round(time.monotonic() - started, 6)
        metadata["exit_code"] = exit_code
        metadata["failure"] = failure
        (out_dir / "job-metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
    if failure is not None:
        print(f"ERROR: {failure}", file=sys.stderr)
        return exit_code or 1
    print(f"CELL OK: {cell['cell_id']} -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
