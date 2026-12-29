#!/usr/bin/env python3
"""Tests for the #14 eigensolver Slurm job scripts.

These tests need no Slurm, no ScaLAPACK and no MPI ranks: commands are checked
in dry-run mode and, for the execution path, with fake binaries and a fake
launcher that writes records in the documented schema.

Run with:
    python3 -m unittest discover -s benchmarks/eigensolver-jobs -p 'test_*.py'
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import plan  # noqa: E402


FAKE_LAUNCHER = """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "-n" ]]; then
  export FAKE_WORLD_SIZE="$2"
  shift 2
fi
exec "$@"
"""

FAKE_BINARY = r'''#!/usr/bin/env python3
import json
import os
import sys
import time

args = sys.argv[1:]


def has(flag):
    return flag in args


def opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


stage = opt("--stage")
n = int(opt("--n", "256"))
tile = int(opt("--tile", "64"))
block = int(opt("--block", str(tile)))
scalar = opt("--scalar", "f64")
threads = int(opt("--threads", "1"))
repeats = int(opt("--repeats", "1"))
warmup = int(opt("--warmup", "0"))
grid = opt("--grid", "1x1")
rows, cols = (int(part) for part in grid.split("x"))
world = int(os.environ.get("FAKE_WORLD_SIZE", str(rows * cols)))
rpn = int(opt("--ranks-per-node", str(world)))
out = opt("--out")
external = has("--backend")
coordinator = "none" if external else opt("--coordinator", "dedicated")

FULL = {"hermitian_eigensolver", "hermitian_generalized_eigensolver"}
BAND = {
    "reduction_to_band",
    "band_to_tridiagonal",
    "thread_per_sweep",
    "bt_band_to_tridiagonal",
    "bt_reduction_to_band",
    "hermitian_eigensolver",
    "hermitian_generalized_eigensolver",
}


def full_band(t):
    d = t // 100
    while d > 1:
        if t % d == 0:
            return t // d
        d -= 1
    return t


def default_chunk(b):
    return max(2 * b, 256)


def default_band(t):
    return t // 4 if t % 4 == 0 else t


if external:
    band = chunk = distributed = None
elif stage in FULL:
    band = full_band(tile)
    chunk = default_chunk(band)
    distributed = 8192
elif stage in BAND:
    band = int(opt("--band", str(default_band(tile))))
    if stage == "band_to_tridiagonal":
        chunk = int(opt("--chunk", str(default_chunk(band))))
        distributed = int(opt("--distributed", "8192"))
    else:
        chunk = None
        distributed = None
else:
    band = chunk = distributed = None

if os.environ.get("FAKE_BAD_N"):
    n = n + 1

common = {
    "stage": stage,
    "scalar": scalar,
    "n": n,
    "tile_size": tile,
    "block_size": block,
    "band_width": band,
    "bulge_chunk": chunk,
    "bulge_distributed": distributed,
    "coordinator": coordinator,
    "serial": False,
    "threads": threads,
    "world_size": world,
    "grid_rows": rows,
    "grid_cols": cols,
    "ranks_per_node": rpn,
    "repeats": repeats,
    "warmup": warmup,
    "setup_includes_thread_per_sweep": stage == "thread_per_sweep",
    "elapsed_seconds": 1.0,
    "elapsed_rank0_seconds": 1.0,
    "setup_seconds": 0.1,
    "info": 0,
    "value": 12.5,
    "hostname": "test-host",
    "kernel": "6.8.0-test",
    "cpu_model": "test cpu",
    "nproc": 16,
    "available_cpus": 16,
    "cpus_allowed": "0-15",
    "mem_total": "MemTotal: 1000 kB",
    "governor": "performance",
    "scaling_driver": "amd-pstate-epp",
    "boost": "0",
    "scaling_max_freq_khz": "3000000",
    "scaling_cur_freq_khz": "3000000",
    "smt_active": "0",
    "rustc": "n/a" if external else "rustc test",
    "mpi_library": "Open MPI test",
    "mpi_version": "3.1",
    "packages": "dlinalg 0.1.0",
    "git_commit": "abc123",
    "git_dirty": False,
    "debug_assertions": False,
    "unix_time_s": int(time.time()),
}
if external:
    common.update(
        {
            "backend": "scalapack",
            "solver": "scalapack",
            "solver_version": "2.2.0",
            "solver_library": "/prefix/lib/libscalapack",
            "lapack_version": "3.12.0",
            "blas_version": "3.12.0",
            "compiler": "mpicc test",
        }
    )

with open(out, "w") as handle:
    for repeat in range(1, repeats + 1):
        sample = dict(common)
        sample["record_kind"] = "sample"
        sample["repeat"] = repeat
        handle.write(json.dumps(sample) + "\n")
    summary = dict(common)
    summary["record_kind"] = "summary"
    summary["median_seconds"] = 1.0
    summary["min_seconds"] = 0.9
    summary["max_seconds"] = 1.1
    summary["sample_count"] = repeats
    handle.write(json.dumps(summary) + "\n")
'''


def write_executable(path: pathlib.Path, text: str) -> pathlib.Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def fake_tools(tmp: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    launcher = write_executable(tmp / "fake-launcher", FAKE_LAUNCHER)
    binary = write_executable(tmp / "fake-eigensolver", FAKE_BINARY)
    driver = write_executable(tmp / "fake-external-driver", FAKE_BINARY)
    return launcher, binary, driver


class PlanTest(unittest.TestCase):
    def test_default_plan_covers_required_settings_and_programs(self):
        steps = plan.build_steps()
        self.assertEqual(steps[0]["name"], "smoke")
        cells = [cell for step in steps for cell in step["cells"]]
        for cell in cells:
            plan.validate_cell(cell)
        self.assertEqual(len({cell["cell_id"] for cell in cells}), len(cells))
        stages = {cell["settings"]["stage"] for cell in cells}
        self.assertEqual(stages, set(plan.STAGES))
        kinds = {cell["kind"] for cell in cells}
        self.assertEqual(kinds, {"dlinalg", "external"})
        coordinators = {cell["settings"]["coordinator"] for cell in cells}
        self.assertEqual(coordinators, {"dedicated", "short-tasks"})
        tiles = {cell["settings"]["tile"] for cell in cells}
        self.assertTrue({16, 32, 64, 128, 256}.issubset(tiles))
        bands = {
            cell["settings"]["band"]
            for cell in cells
            if cell["settings"]["band"] is not None
        }
        self.assertTrue({16, 32, 64, 128}.issubset(bands))
        chunks = {
            cell["settings"]["chunk"]
            for cell in cells
            if cell["settings"]["chunk"] is not None
        }
        self.assertTrue({16, 32, 64, 128, 256, 512}.issubset(chunks))
        rpns = {cell["resources"]["ranks_per_node"] for cell in cells}
        self.assertTrue({1, 2, 4}.issubset(rpns))
        threads = {cell["resources"]["threads"] for cell in cells}
        self.assertTrue({1, 4, 8}.issubset(threads))
        external_cells = [cell for cell in cells if cell["kind"] == "external"]
        self.assertTrue(external_cells)
        for cell in external_cells:
            self.assertIn(cell["settings"]["stage"], plan.EXTERNAL_STAGES)

    def test_node_hour_estimate_is_walltime_times_nodes(self):
        steps = plan.build_steps()
        total = 0.0
        for step in steps:
            expected = sum(
                cell["resources"]["nodes"]
                * plan.parse_walltime(cell["resources"]["walltime"])
                / 3600.0
                for cell in step["cells"]
            )
            self.assertAlmostEqual(plan.step_node_hours(step["cells"]), expected)
            total += expected
        rows = plan.estimate_rows(steps)
        self.assertEqual(rows[0]["step"], "smoke")
        self.assertEqual(rows[-1]["step"], "total")
        self.assertEqual(rows[-1]["cells"], sum(row["cells"] for row in rows[:-1]))
        self.assertAlmostEqual(rows[-1]["node_hours_upper_bound"], round(total, 3))

    def test_validation_rejects_invalid_cells(self):
        base = plan.build_steps()[0]["cells"][0]

        def mutated(**changes):
            cell = copy.deepcopy(base)
            for path, value in changes.items():
                target = cell
                parts = path.split(".")
                for part in parts[:-1]:
                    target = target[part]
                target[parts[-1]] = value
            return cell

        cases = [
            mutated(**{"settings.band": 12}),
            mutated(**{"settings.chunk": 8}),
            mutated(**{"resources.ranks_per_node": 3}),
            mutated(**{"settings.grid": "2x3"}),
            mutated(**{"settings.stage": "thread_per_sweep"}),
            mutated(
                **{
                    "settings.stage": "hermitian_eigensolver",
                    "settings.band": 8,
                    "settings.chunk": None,
                }
            ),
            mutated(
                **{
                    "settings.stage": "hermitian_eigensolver",
                    "settings.band": None,
                    "settings.chunk": 16,
                }
            ),
            mutated(**{"kind": "external", "settings.stage": "reduction_to_band"}),
            mutated(**{"resources.nodes": 2}),
            mutated(
                **{
                    "settings.stage": "hermitian_eigensolver",
                    "settings.tile": 1,
                    "settings.block": 1,
                    "settings.band": True,
                    "settings.chunk": None,
                    "settings.distributed": None,
                }
            ),
        ]
        for cell in cases:
            with self.assertRaises(ValueError):
                plan.validate_cell(cell)

    def test_dry_run_and_write_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            plan_dir = tmp_path / "plan"
            out_root = tmp_path / "results"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "plan.py"),
                    "--dry-run",
                    "--steps",
                    "smoke",
                    "--plan-dir",
                    str(plan_dir),
                    "--out-root",
                    str(out_root),
                    "--partition",
                    "testpart",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("No Slurm job was submitted", proc.stdout)
            self.assertIn("node-hours are upper bounds", proc.stdout.lower())
            self.assertFalse(plan_dir.exists())
            self.assertFalse(out_root.exists())

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "plan.py"),
                    "--write",
                    str(plan_dir),
                    "--steps",
                    "smoke",
                    "--out-root",
                    str(out_root),
                    "--partition",
                    "testpart",
                    "--dlinalg-binary",
                    "/opt/dlinalg/eigensolver",
                    "--external-driver",
                    "/opt/scalapack/dlinalg-external-scalapack",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((plan_dir / "manifest.json").read_text())
            self.assertEqual(len(manifest["cells"]), 3)
            estimate = json.loads((plan_dir / "estimate.json").read_text())
            self.assertEqual(estimate[-1]["cells"], 3)
            commands = (plan_dir / "submit-commands.txt").read_text().splitlines()
            self.assertEqual(len(commands), 3)
            for command in commands:
                self.assertIn("sbatch ", command)
                self.assertIn("--exclusive", command)
                self.assertIn("--nodes=1", command)
                self.assertIn("--ntasks=4", command)
                self.assertIn("--ntasks-per-node=4", command)
                self.assertIn("--partition=testpart", command)
                self.assertIn(str(HERE / "job.sbatch"), command)
                self.assertIn(f"DLINALG_JOB_SCRIPTS_DIR={HERE}", command)
                self.assertNotIn("'$HOME", command)
            self.assertIn("DLINALG_EXTERNAL_DRIVER=/opt/scalapack/dlinalg-external-scalapack", commands[2])
            self.assertIn("DLINALG_BINARY=/opt/dlinalg/eigensolver", commands[0])
            for cell in manifest["cells"]:
                path = pathlib.Path(cell["path"])
                self.assertTrue(path.is_file())
                self.assertEqual(json.loads(path.read_text())["cell_id"], cell["cell_id"])
            self.assertFalse(out_root.exists())

    def test_shell_syntax(self):
        proc = subprocess.run(
            ["bash", "-n", str(HERE / "job.sbatch")],
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class RunCellTest(unittest.TestCase):
    def make_cell(self, tmp: pathlib.Path, launcher: pathlib.Path, kind: str) -> pathlib.Path:
        cell = plan.make_cell(
            step="test",
            cell_id=f"test-{kind}",
            kind=kind,
            stage=(
                "band_to_tridiagonal"
                if kind == "dlinalg"
                else "hermitian_eigensolver"
            ),
            scalar="f64",
            n=64,
            tile=16,
            band=16 if kind == "dlinalg" else None,
            chunk=32 if kind == "dlinalg" else None,
            world_size=4,
            ranks_per_node=4,
            threads=1,
            walltime="00:05:00",
            repeats=2,
            warmup=1,
            launcher_template=str(launcher),
        )
        path = tmp / f"{kind}.json"
        path.write_text(json.dumps(cell))
        return path

    def test_dry_run_prints_commands_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, driver = fake_tools(tmp_path)
            out_root = tmp_path / "results"
            for kind in ("dlinalg", "external"):
                cell_path = self.make_cell(tmp_path, launcher, kind)
                cmd = [
                    sys.executable,
                    str(HERE / "run_cell.py"),
                    "--cell",
                    str(cell_path),
                    "--dlinalg-binary",
                    str(binary),
                    "--external-driver",
                    str(driver),
                    "--out-root",
                    str(out_root),
                    "--dry-run",
                ]
                proc = subprocess.run(cmd, text=True, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("DRY RUN OK", proc.stdout)
                self.assertIn("--stage", proc.stdout)
                self.assertIn("--ranks-per-node 4", proc.stdout)
                if kind == "dlinalg":
                    self.assertIn("--coordinator dedicated", proc.stdout)
                    self.assertIn("--chunk 32", proc.stdout)
                    self.assertIn("DLINALG_CMD=", proc.stdout)
                else:
                    self.assertIn("external-eigensolver/run.py", proc.stdout)
                    self.assertIn("--backend scalapack", proc.stdout)
                    self.assertIn("EXTERNAL_CMD=", proc.stdout)
            self.assertFalse(out_root.exists())

    def test_refuses_output_inside_repository_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, _ = fake_tools(tmp_path)
            cell_path = self.make_cell(tmp_path, launcher, "dlinalg")
            out_dir = REPO / "benchmarks" / "eigensolver-jobs" / "should-not-exist"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_cell.py"),
                    "--cell",
                    str(cell_path),
                    "--dlinalg-binary",
                    str(binary),
                    "--out-dir",
                    str(out_dir),
                    "--dry-run",
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("inside the repository checkout", proc.stderr)
            self.assertNotIn("worker slot", proc.stderr)
            self.assertFalse(out_dir.exists())

    def test_fake_execution_validates_records_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, driver = fake_tools(tmp_path)
            out_root = tmp_path / "results"
            for kind in ("dlinalg", "external"):
                cell_path = self.make_cell(tmp_path, launcher, kind)
                cmd = [
                    sys.executable,
                    str(HERE / "run_cell.py"),
                    "--cell",
                    str(cell_path),
                    "--dlinalg-binary",
                    str(binary),
                    "--external-driver",
                    str(driver),
                    "--out-root",
                    str(out_root),
                ]
                proc = subprocess.run(cmd, text=True, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                out_dir = out_root / "test" / f"test-{kind}"
                metadata = json.loads((out_dir / "job-metadata.json").read_text())
                self.assertEqual(metadata["cell_id"], f"test-{kind}")
                self.assertEqual(metadata["exit_code"], 0)
                self.assertIsNone(metadata["failure"])
                self.assertEqual(metadata["host"]["hostname"], os.uname().nodename)
                self.assertIn("dlinalg_sha256", metadata["binaries"])
                self.assertIn("commands", metadata)
                if kind == "dlinalg":
                    validation = metadata["validation"]
                    self.assertEqual(validation["sample_count"], 2)
                    self.assertEqual(validation["summary"]["stage"], "band_to_tridiagonal")
                    self.assertTrue((out_dir / "records.jsonl").is_file())
                else:
                    validation = metadata["validation"]
                    self.assertTrue(validation["comparison_ok"])
                    self.assertEqual(
                        validation["external"]["summary"]["stage"],
                        "hermitian_eigensolver",
                    )
                    self.assertTrue((out_dir / "comparison.json").is_file())

    def test_fake_execution_rejects_wrong_record_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, _ = fake_tools(tmp_path)
            cell_path = self.make_cell(tmp_path, launcher, "dlinalg")
            env = dict(os.environ)
            env["FAKE_BAD_N"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_cell.py"),
                    "--cell",
                    str(cell_path),
                    "--dlinalg-binary",
                    str(binary),
                    "--out-root",
                    str(tmp_path / "results"),
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("setting n", proc.stderr)
            metadata = json.loads(
                (
                    tmp_path / "results" / "test" / "test-dlinalg" / "job-metadata.json"
                ).read_text()
            )
            self.assertIsNotNone(metadata["failure"])

    def test_job_sbatch_dry_run_needs_no_slurm(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, driver = fake_tools(tmp_path)
            cell_path = self.make_cell(tmp_path, launcher, "dlinalg")
            env = dict(os.environ)
            env.pop("SLURM_JOB_ID", None)
            env["DLINALG_BINARY"] = str(binary)
            env["DLINALG_EXTERNAL_DRIVER"] = str(driver)
            env["DLINALG_OUT_ROOT"] = str(tmp_path / "results")
            proc = subprocess.run(
                ["bash", str(HERE / "job.sbatch"), str(cell_path), "--dry-run"],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("DRY RUN OK", proc.stdout)
            self.assertFalse((tmp_path / "results").exists())

            proc = subprocess.run(
                ["bash", str(HERE / "job.sbatch"), str(cell_path)],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("SLURM_JOB_ID", proc.stderr)

    def test_job_sbatch_finds_run_cell_from_spooled_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, driver = fake_tools(tmp_path)
            cell_path = self.make_cell(tmp_path, launcher, "dlinalg")
            spool_dir = tmp_path / "spool"
            spool_dir.mkdir()
            spooled = spool_dir / "job.sbatch"
            spooled.write_text((HERE / "job.sbatch").read_text())
            env = dict(os.environ)
            env.pop("SLURM_JOB_ID", None)
            env["DLINALG_JOB_SCRIPTS_DIR"] = str(HERE)
            env["DLINALG_BINARY"] = str(binary)
            env["DLINALG_EXTERNAL_DRIVER"] = str(driver)
            env["DLINALG_OUT_ROOT"] = str(tmp_path / "results")
            proc = subprocess.run(
                ["bash", str(spooled), str(cell_path), "--dry-run"],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("DRY RUN OK", proc.stdout)
            self.assertFalse((tmp_path / "results").exists())

            # Without any resolvable scripts directory, fail cleanly.
            env.pop("DLINALG_JOB_SCRIPTS_DIR")
            env["SLURM_SUBMIT_DIR"] = str(tmp_path / "empty-submit")
            proc = subprocess.run(
                ["bash", str(spooled), str(cell_path), "--dry-run"],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("run_cell.py", proc.stderr)

    def test_slurm_allocation_matches_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, _ = fake_tools(tmp_path)
            cell_path = self.make_cell(tmp_path, launcher, "dlinalg")
            out_root = tmp_path / "results"
            env = dict(os.environ)
            env.update(
                {
                    "SLURM_JOB_ID": "12345",
                    "SLURM_JOB_NUM_NODES": "1",
                    "SLURM_NTASKS": "4",
                    "SLURM_NTASKS_PER_NODE": "4(x1)",
                    "SLURM_CPUS_PER_TASK": "1",
                }
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_cell.py"),
                    "--cell",
                    str(cell_path),
                    "--dlinalg-binary",
                    str(binary),
                    "--out-root",
                    str(out_root),
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(
                (out_root / "test" / "test-dlinalg" / "records.jsonl").is_file()
            )

    def test_slurm_allocation_mismatch_fails_before_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            launcher, binary, _ = fake_tools(tmp_path)
            cell_path = self.make_cell(tmp_path, launcher, "dlinalg")
            out_root = tmp_path / "results"
            env = dict(os.environ)
            env.update(
                {
                    "SLURM_JOB_ID": "12345",
                    "SLURM_JOB_NUM_NODES": "1",
                    "SLURM_NTASKS": "8",
                    "SLURM_NTASKS_PER_NODE": "4(x1)",
                    "SLURM_CPUS_PER_TASK": "1",
                }
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_cell.py"),
                    "--cell",
                    str(cell_path),
                    "--dlinalg-binary",
                    str(binary),
                    "--out-root",
                    str(out_root),
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("SLURM_NTASKS", proc.stderr)
            self.assertFalse((out_root / "test" / "test-dlinalg").exists())


if __name__ == "__main__":
    unittest.main()
