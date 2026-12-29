#!/usr/bin/env python3
"""Tests for the external comparison harness that need no ScaLAPACK or MPI.

Run with:
    python3 -m unittest discover -s benchmarks/external-eigensolver -p 'test_*.py'
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent


def load_run_module():
    spec = importlib.util.spec_from_file_location("external_run", HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


run = load_run_module()


def make_summary(**overrides):
    record = {
        "record_kind": "summary",
        "stage": "hermitian_eigensolver",
        "scalar": "f64",
        "n": 9,
        "tile_size": 4,
        "block_size": 4,
        "band_width": None,
        "bulge_chunk": None,
        "bulge_distributed": None,
        "coordinator": "none",
        "serial": False,
        "threads": 1,
        "world_size": 4,
        "grid_rows": 2,
        "grid_cols": 2,
        "ranks_per_node": 4,
        "repeats": 1,
        "warmup": 0,
        "setup_includes_thread_per_sweep": False,
        "elapsed_seconds": 1.0,
        "elapsed_rank0_seconds": 1.0,
        "setup_seconds": 0.1,
        "median_seconds": 1.0,
        "min_seconds": 1.0,
        "max_seconds": 1.0,
        "sample_count": 1,
        "info": 0,
        "value": 12.5,
        "hostname": "host",
        "kernel": "6.8.0",
        "cpu_model": "test cpu",
        "nproc": 8,
        "available_cpus": 8,
        "cpus_allowed": "0-7",
        "mem_total": "MemTotal: 1000 kB",
        "governor": "performance",
        "scaling_driver": "amd-pstate-epp",
        "boost": "0",
        "scaling_max_freq_khz": "3000000",
        "scaling_cur_freq_khz": "3000000",
        "smt_active": "0",
        "rustc": "rustc 1.89.0",
        "mpi_library": "Open MPI v4.1.6",
        "mpi_version": "3.1",
        "packages": "dlinalg 0.1.0",
        "git_commit": "abc",
        "git_dirty": False,
        "debug_assertions": False,
        "unix_time_s": 1,
        "backend": "scalapack",
        "solver": "scalapack",
        "solver_version": "2.2.0",
        "solver_library": "/prefix/lib/libscalapack",
        "lapack_version": "3.12.0",
        "blas_version": "3.12.0",
        "compiler": "mpicc: gcc 13; mpif90: gfortran 13",
    }
    record.update(overrides)
    return record


class SchemaTest(unittest.TestCase):
    def test_driver_emits_same_record_keys_as_benchmark(self):
        support = (REPO / "dlinalg/benches/support/mod.rs").read_text()
        start = support.index("pub fn write_record(")
        end = support.index("type StageRun", start)
        rust_keys = set(
            re.findall(
                r'json\.(?:str|usize|opt_usize|bool|f64|opt_f64)\(\s*"([a-z0-9_]+)"',
                support[start:end],
            )
        )
        self.assertTrue(set(run.BASE_KEYS).issubset(rust_keys))
        self.assertTrue(set(run.SUMMARY_KEYS).issubset(rust_keys))
        self.assertTrue(run.BASE_KEYS)
        driver = (HERE / "driver.c").read_text()
        for key in run.BASE_KEYS + run.SUMMARY_KEYS:
            self.assertIn(f'"{key}"', driver, f"driver.c misses record key {key}")


class CommandTest(unittest.TestCase):
    def test_dry_run_uses_identical_problem_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "out"
            cmd = [
                sys.executable,
                str(HERE / "run.py"),
                "--dlinalg-binary",
                "/fake/eigensolver",
                "--external-driver",
                "/fake/driver",
                "--launcher",
                "mpiexec --oversubscribe",
                "--ranks",
                "4",
                "--stage",
                "hermitian_generalized_eigensolver",
                "--n",
                "9",
                "--tile",
                "4",
                "--block",
                "4",
                "--grid",
                "2x2",
                "--scalar",
                "c64",
                "--threads",
                "2",
                "--repeats",
                "3",
                "--warmup",
                "1",
                "--ranks-per-node",
                "4",
                "--out-dir",
                str(out_dir),
                "--dry-run",
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(out_dir.exists())
            lines = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines())
            dlinalg = shlex.split(lines["DLINALG_CMD"])
            external = shlex.split(lines["EXTERNAL_CMD"])
            self.assertEqual(dlinalg[:3], ["mpiexec", "--oversubscribe", "-n"])
            self.assertEqual(external[:3], ["mpiexec", "--oversubscribe", "-n"])
            self.assertIn("--coordinator", dlinalg)
            self.assertIn("--backend", external)
            common_flags = [
                "--stage",
                "--n",
                "--tile",
                "--block",
                "--grid",
                "--scalar",
                "--threads",
                "--repeats",
                "--warmup",
                "--ranks-per-node",
            ]
            for flag in common_flags:
                di = dlinalg.index(flag)
                ei = external.index(flag)
                self.assertEqual(dlinalg[di + 1], external[ei + 1], flag)
            self.assertIn("OMP_NUM_THREADS=2", lines["EXTERNAL_ENV"])
            self.assertIn("OPENBLAS_NUM_THREADS=2", lines["EXTERNAL_ENV"])
            self.assertIn("MKL_NUM_THREADS=2", lines["EXTERNAL_ENV"])


class CompareTest(unittest.TestCase):
    def test_matching_records_pass(self):
        dlinalg = make_summary(coordinator="dedicated", value=12.5, median_seconds=2.0)
        external = make_summary(coordinator="none", value=12.5, median_seconds=1.0)
        result = run.compare_summaries(dlinalg, external, 1e-8)
        self.assertTrue(result["ok"])
        self.assertEqual(result["settings_mismatches"], [])
        self.assertEqual(result["value_abs_diff"], 0.0)
        self.assertAlmostEqual(result["speedup_dlinalg_over_external"], 2.0)

    def test_setting_mismatch_fails(self):
        dlinalg = make_summary()
        external = make_summary(n=10)
        result = run.compare_summaries(dlinalg, external, 1e-8)
        self.assertFalse(result["ok"])
        self.assertEqual(result["settings_mismatches"][0]["key"], "n")

    def test_value_mismatch_fails(self):
        dlinalg = make_summary(value=12.5)
        external = make_summary(value=12.6)
        result = run.compare_summaries(dlinalg, external, 1e-8)
        self.assertFalse(result["ok"])
        self.assertFalse(result["value_ok"])

    def test_nonzero_external_info_fails(self):
        dlinalg = make_summary()
        for info in (-14, 2):
            with self.subTest(info=info):
                external = make_summary(info=info)
                result = run.compare_summaries(dlinalg, external, 1e-8)
                self.assertFalse(result["ok"])
                self.assertFalse(result["info_ok"])
                self.assertEqual(result["external_info"], info)

    def test_validation_rejects_missing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "records.jsonl"
            path.write_text(json.dumps({"record_kind": "summary"}) + "\n")
            with self.assertRaises(ValueError):
                run.find_summary(run.load_records(path), "test")

    def test_main_runs_fake_programs_and_writes_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            payload = make_summary()
            writer = (
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "out = args[args.index('--out') + 1]\n"
                f"record = {payload!r}\n"
                "record['coordinator'] = 'dedicated' if '--coordinator' in args else 'none'\n"
                "with open(out, 'w') as f:\n"
                "    f.write(json.dumps(record) + '\\n')\n"
            )
            for name in ("dlinalg", "driver"):
                path = tmp_path / name
                path.write_text(writer)
                path.chmod(path.stat().st_mode | stat.S_IXUSR)
            out_dir = tmp_path / "out"
            code = run.main(
                [
                    "--dlinalg-binary",
                    str(tmp_path / "dlinalg"),
                    "--external-driver",
                    str(tmp_path / "driver"),
                    "--launcher",
                    "",
                    "--ranks",
                    "1",
                    "--stage",
                    payload["stage"],
                    "--n",
                    str(payload["n"]),
                    "--tile",
                    str(payload["tile_size"]),
                    "--block",
                    str(payload["block_size"]),
                    "--grid",
                    "2x2",
                    "--scalar",
                    payload["scalar"],
                    "--threads",
                    str(payload["threads"]),
                    "--repeats",
                    str(payload["repeats"]),
                    "--ranks-per-node",
                    str(payload["ranks_per_node"]),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(code, 0)
            comparison = json.loads((out_dir / "comparison.json").read_text())
            self.assertTrue(comparison["comparison"]["ok"])
            self.assertEqual(comparison["settings"]["n"], 9)


class BuildScriptTest(unittest.TestCase):
    def test_build_script_dry_run_pins_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = pathlib.Path(tmp) / "prefix"
            proc = subprocess.run(
                [
                    "bash",
                    str(HERE / "build.sh"),
                    "--dry-run",
                    "--prefix",
                    str(prefix),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("2.2.0", proc.stdout)
            self.assertIn("3.12.0", proc.stdout)
            self.assertIn("8862fc9673acf5f87a474aaa71cd74ae27e9bbeee475dbd7292cec5b8bcbdcf3", proc.stdout)
            self.assertIn("eac9570f8e0ad6f30ce4b963f4f033f0f643e7c3912fc9ee6cd99120675ad48b", proc.stdout)
            self.assertIn("dlinalg-external-scalapack", proc.stdout)
            self.assertIn("-DCMAKE_INSTALL_LIBDIR=lib", proc.stdout)
            self.assertFalse(prefix.exists())


if __name__ == "__main__":
    unittest.main()
