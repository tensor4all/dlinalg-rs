#!/usr/bin/env python3
"""Generate and dry-run the Slurm plan for the #14 eigensolver measurements.

This script only describes and checks jobs.  It never submits anything and it
never runs a measurement.  The cells cover the benchmark program from PR #41
(all stages and the full solvers) and the external ScaLAPACK comparison from
PR #42.

Every cell records the host, hardware, versions and settings through the JSON
Lines records written by the two programs, and run_cell.py adds a
job-metadata.json with the Slurm allocation and binary hashes.

Node-hours are an upper bound computed from each cell's wall-time limit:
nodes * walltime.  They are planning limits, not measured runtimes.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
JOB_SCRIPT = SCRIPT_DIR / "job.sbatch"

SCALARS = ("f64", "f32", "c64", "c32")
COORDINATORS = ("dedicated", "short-tasks")
STAGES = (
    "reduction_to_band",
    "band_to_tridiagonal",
    "thread_per_sweep",
    "tridiagonal_eigen",
    "bt_band_to_tridiagonal",
    "bt_reduction_to_band",
    "cholesky",
    "gen_to_std",
    "solve_lower_adjoint",
    "hermitian_eigensolver",
    "hermitian_generalized_eigensolver",
)
BAND_STAGES = (
    "reduction_to_band",
    "band_to_tridiagonal",
    "thread_per_sweep",
    "bt_band_to_tridiagonal",
    "bt_reduction_to_band",
    "hermitian_eigensolver",
    "hermitian_generalized_eigensolver",
)
BULGE_STAGES = ("band_to_tridiagonal",)
FULL_SOLVER_STAGES = ("hermitian_eigensolver", "hermitian_generalized_eigensolver")
EXTERNAL_STAGES = FULL_SOLVER_STAGES

DEFAULT_LAUNCHER_TEMPLATE = (
    "srun --mpi=pmix --ntasks-per-node={ranks_per_node} "
    "--cpus-per-task={threads} --cpu-bind=cores"
)
DEFAULT_OUT_ROOT = "$HOME/work/dlinalg-eigensolver-jobs/results"
DEFAULT_PLAN_DIR = "$HOME/work/dlinalg-eigensolver-jobs/plan"


def full_solver_band_size(tile: int) -> int:
    """Same derivation as dlinalg::eigensolver::getBandSize."""
    divisor = tile // 100
    while divisor > 1:
        if tile % divisor == 0:
            return tile // divisor
        divisor -= 1
    return tile


def default_chunk(band: int) -> int:
    return max(2 * band, 256)


def default_band(tile: int) -> int:
    return tile // 4 if tile % 4 == 0 else tile


def default_grid(world_size: int) -> tuple[int, int]:
    rows = next(
        (
            r
            for r in range(world_size, 0, -1)
            if world_size % r == 0 and r * r <= world_size
        ),
        1,
    )
    return rows, world_size // rows


def parse_grid(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", value)
    if not match:
        raise ValueError(f"invalid grid '{value}': expected <rows>x<columns>")
    rows, cols = int(match.group(1)), int(match.group(2))
    if rows < 1 or cols < 1:
        raise ValueError(f"invalid grid '{value}': dimensions must be positive")
    return rows, cols


def parse_walltime(value: str) -> int:
    match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)", value)
    if not match:
        raise ValueError(f"invalid walltime '{value}': expected HH:MM:SS")
    hours, minutes, seconds = (int(part) for part in match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    if total <= 0:
        raise ValueError(f"invalid walltime '{value}': must be positive")
    return total


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def resolve_settings(cell: dict[str, Any]) -> dict[str, Any]:
    """Validate a cell's settings and return the effective benchmark settings."""
    settings = cell.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("cell.settings must be an object")
    resources = cell.get("resources")
    if not isinstance(resources, dict):
        raise ValueError("cell.resources must be an object")
    kind = cell.get("kind")
    if kind not in ("dlinalg", "external"):
        raise ValueError(f"cell.kind must be 'dlinalg' or 'external', got {kind!r}")

    stage = settings.get("stage")
    if stage not in STAGES:
        raise ValueError(f"invalid stage {stage!r}")
    scalar = settings.get("scalar", "f64")
    if scalar not in SCALARS:
        raise ValueError(f"invalid scalar {scalar!r}")
    coordinator = settings.get("coordinator", "dedicated")
    if coordinator not in COORDINATORS:
        raise ValueError(f"invalid coordinator {coordinator!r}")
    serial = settings.get("serial", False)
    if not isinstance(serial, bool):
        raise ValueError("settings.serial must be a boolean")

    n = _positive_int(settings.get("n"), "settings.n")
    tile = _positive_int(settings.get("tile"), "settings.tile")
    repeats = _positive_int(settings.get("repeats", 1), "settings.repeats")
    warmup = settings.get("warmup", 0)
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"settings.warmup must be a non-negative integer, got {warmup!r}")
    block = _optional_positive_int(settings.get("block"), "settings.block")
    if block is None:
        block = tile
    if block % tile != 0:
        raise ValueError(f"block {block} must be a positive multiple of tile {tile}")

    world_size = _positive_int(resources.get("world_size"), "resources.world_size")
    ranks_per_node = _positive_int(
        resources.get("ranks_per_node"), "resources.ranks_per_node"
    )
    nodes = _positive_int(resources.get("nodes"), "resources.nodes")
    threads = _positive_int(resources.get("threads"), "resources.threads")
    cpus_per_task = _positive_int(
        resources.get("cpus_per_task"), "resources.cpus_per_task"
    )
    if cpus_per_task < threads:
        raise ValueError(
            f"cpus_per_task {cpus_per_task} is smaller than threads {threads}"
        )
    if world_size % ranks_per_node != 0:
        raise ValueError(
            f"ranks_per_node {ranks_per_node} must divide world_size {world_size}"
        )
    if nodes != world_size // ranks_per_node:
        raise ValueError(
            f"nodes {nodes} does not match world_size {world_size} / "
            f"ranks_per_node {ranks_per_node}"
        )
    parse_walltime(str(resources.get("walltime", "")))
    if resources.get("exclusive") is not True:
        raise ValueError("resources.exclusive must be true for a measurement cell")
    launcher = cell.get("launcher")
    if not isinstance(launcher, list) or not launcher or not all(
        isinstance(token, str) and token for token in launcher
    ):
        raise ValueError("cell.launcher must be a non-empty list of strings")

    raw_grid = settings.get("grid")
    if raw_grid is None:
        grid_rows, grid_cols = default_grid(world_size)
    else:
        if not isinstance(raw_grid, str):
            raise ValueError("settings.grid must be a string like 2x2 or null")
        grid_rows, grid_cols = parse_grid(raw_grid)
    if grid_rows * grid_cols != world_size:
        raise ValueError(
            f"grid {grid_rows}x{grid_cols} must multiply to world_size {world_size}"
        )

    if stage == "thread_per_sweep" and world_size != 1:
        raise ValueError("thread_per_sweep requires world_size 1")
    if kind == "external":
        if stage not in EXTERNAL_STAGES:
            raise ValueError(
                f"external comparison supports only {', '.join(EXTERNAL_STAGES)}, "
                f"got {stage}"
            )
        if serial:
            raise ValueError("external comparison does not support settings.serial")
        if settings.get("band") is not None or settings.get("chunk") is not None or (
            settings.get("distributed") is not None
        ):
            raise ValueError(
                "external comparison does not accept band/chunk/distributed settings"
            )

    band_width: int | None = None
    bulge_chunk: int | None = None
    bulge_distributed: int | None = None
    if stage in FULL_SOLVER_STAGES:
        derived_band = full_solver_band_size(tile)
        derived_chunk = default_chunk(derived_band)
        derived_distributed = 8192
        requested_band = _optional_positive_int(settings.get("band"), "settings.band")
        requested_chunk = _optional_positive_int(
            settings.get("chunk"), "settings.chunk"
        )
        requested_distributed = _optional_positive_int(
            settings.get("distributed"), "settings.distributed"
        )
        if requested_band is not None and requested_band != derived_band:
            raise ValueError(
                f"stage {stage} derives band {derived_band} from tile {tile}; "
                f"got band {requested_band}"
            )
        if requested_chunk is not None and requested_chunk != derived_chunk:
            raise ValueError(
                f"stage {stage} uses default bulge chunk {derived_chunk}; "
                f"got chunk {requested_chunk}"
            )
        if requested_distributed is not None and requested_distributed != derived_distributed:
            raise ValueError(
                f"stage {stage} uses distributed block {derived_distributed}; "
                f"got distributed {requested_distributed}"
            )
        band_width = derived_band
        bulge_chunk = derived_chunk
        bulge_distributed = derived_distributed
    elif stage in BAND_STAGES:
        requested_band = settings.get("band")
        band = default_band(tile) if requested_band is None else _positive_int(
            requested_band, "settings.band"
        )
        if band < 1 or tile % band != 0:
            raise ValueError(f"band {band} must be a positive divisor of tile {tile}")
        band_width = band
        if stage in BULGE_STAGES:
            requested_chunk = settings.get("chunk")
            chunk = default_chunk(band) if requested_chunk is None else _positive_int(
                requested_chunk, "settings.chunk"
            )
            if chunk < band:
                raise ValueError(f"chunk {chunk} must be at least the band width {band}")
            requested_distributed = settings.get("distributed")
            distributed = 8192 if requested_distributed is None else _positive_int(
                requested_distributed, "settings.distributed"
            )
            bulge_chunk = chunk
            bulge_distributed = distributed
        else:
            if settings.get("chunk") is not None or settings.get("distributed") is not None:
                raise ValueError(f"stage {stage} does not use chunk or distributed")
    else:
        if any(
            settings.get(key) is not None
            for key in ("band", "chunk", "distributed")
        ):
            raise ValueError(f"stage {stage} does not use band, chunk or distributed")

    return {
        "stage": stage,
        "scalar": scalar,
        "n": n,
        "tile_size": tile,
        "block_size": block,
        "band_width": band_width,
        "bulge_chunk": bulge_chunk,
        "bulge_distributed": bulge_distributed,
        "coordinator": coordinator,
        "serial": serial,
        "threads": threads,
        "world_size": world_size,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "ranks_per_node": ranks_per_node,
        "repeats": repeats,
        "warmup": warmup,
    }


def validate_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """Validate all fields of a cell and return its resolved settings."""
    for key in ("cell_id", "step", "kind", "resources", "settings"):
        if key not in cell:
            raise ValueError(f"cell misses field {key!r}")
    if not isinstance(cell["cell_id"], str) or not cell["cell_id"]:
        raise ValueError("cell.cell_id must be a non-empty string")
    if not isinstance(cell["step"], str) or not cell["step"]:
        raise ValueError("cell.step must be a non-empty string")
    return resolve_settings(cell)


def cell_node_hours(cell: dict[str, Any]) -> float:
    """Upper bound from the wall-time limit: nodes * walltime in hours."""
    resources = cell["resources"]
    seconds = parse_walltime(resources["walltime"])
    return resources["nodes"] * seconds / 3600.0


def step_node_hours(cells: list[dict[str, Any]]) -> float:
    return sum(cell_node_hours(cell) for cell in cells)


def make_cell(
    *,
    step: str,
    cell_id: str,
    kind: str,
    stage: str,
    scalar: str,
    n: int,
    tile: int,
    world_size: int,
    ranks_per_node: int,
    threads: int,
    walltime: str,
    launcher_template: str,
    block: int | None = None,
    band: int | None = None,
    chunk: int | None = None,
    distributed: int | None = None,
    coordinator: str = "dedicated",
    repeats: int = 3,
    warmup: int = 1,
    serial: bool = False,
    partition: str | None = None,
    description: str = "",
) -> dict[str, Any]:
    if world_size % ranks_per_node != 0:
        raise ValueError(
            f"{cell_id}: ranks_per_node {ranks_per_node} does not divide "
            f"world_size {world_size}"
        )
    nodes = world_size // ranks_per_node
    grid_rows, grid_cols = default_grid(world_size)
    formatted_launcher = launcher_template.format(
        world_size=world_size,
        ranks_per_node=ranks_per_node,
        nodes=nodes,
        threads=threads,
        cpus_per_task=threads,
    )
    cell = {
        "cell_id": cell_id,
        "step": step,
        "kind": kind,
        "description": description,
        "resources": {
            "nodes": nodes,
            "world_size": world_size,
            "ranks_per_node": ranks_per_node,
            "threads": threads,
            "cpus_per_task": threads,
            "walltime": walltime,
            "exclusive": True,
            "partition": partition or None,
        },
        "settings": {
            "stage": stage,
            "scalar": scalar,
            "n": n,
            "tile": tile,
            "block": block,
            "band": band,
            "chunk": chunk,
            "distributed": distributed,
            "coordinator": coordinator,
            "grid": f"{grid_rows}x{grid_cols}",
            "repeats": repeats,
            "warmup": warmup,
            "serial": serial,
        },
        "launcher": shlex.split(formatted_launcher),
    }
    validate_cell(cell)
    return cell


def build_steps(
    launcher_template: str = DEFAULT_LAUNCHER_TEMPLATE,
    partition: str | None = None,
) -> list[dict[str, Any]]:
    """Build the ordered measurement plan; smoke is always the first step."""
    common = {"launcher_template": launcher_template, "partition": partition}
    steps: list[dict[str, Any]] = []

    # 1. Smoke: tiny matrices, one node, both programs.
    smoke = [
        make_cell(
            step="smoke",
            cell_id="smoke-dlinalg-band",
            kind="dlinalg",
            stage="band_to_tridiagonal",
            scalar="f64",
            n=64,
            tile=16,
            band=16,
            chunk=32,
            world_size=4,
            ranks_per_node=4,
            threads=1,
            walltime="00:10:00",
            repeats=1,
            warmup=0,
            description="Small smoke case for the dlinalg band-to-tridiagonal benchmark.",
            **common,
        ),
        make_cell(
            step="smoke",
            cell_id="smoke-dlinalg-full",
            kind="dlinalg",
            stage="hermitian_eigensolver",
            scalar="f64",
            n=64,
            tile=16,
            world_size=4,
            ranks_per_node=4,
            threads=1,
            walltime="00:10:00",
            repeats=1,
            warmup=0,
            description="Small smoke case for the full dlinalg standard eigensolver.",
            **common,
        ),
        make_cell(
            step="smoke",
            cell_id="smoke-external",
            kind="external",
            stage="hermitian_eigensolver",
            scalar="f64",
            n=64,
            tile=16,
            world_size=4,
            ranks_per_node=4,
            threads=1,
            walltime="00:15:00",
            repeats=1,
            warmup=0,
            description="Small smoke case for the external ScaLAPACK comparison.",
            **common,
        ),
    ]
    steps.append({"name": "smoke", "cells": smoke})

    # 2. Strong scaling of every collective stage and both full solvers.
    scaling_cells: list[dict[str, Any]] = []
    scaling_configs = (
        ("r4-1n", 4, 4),
        ("r4-2n", 4, 2),
        ("r2-2n", 2, 1),
        ("r8-2n", 8, 4),
    )
    collective_stages = [stage for stage in STAGES if stage != "thread_per_sweep"]
    for stage in collective_stages:
        for n in (512, 1024, 2048):
            for config_name, world_size, ranks_per_node in scaling_configs:
                full = stage in FULL_SOLVER_STAGES
                walltime = (
                    ("00:30:00" if n <= 1024 else "01:00:00")
                    if full
                    else ("00:15:00" if n <= 1024 else "00:30:00")
                )
                kwargs: dict[str, Any] = {}
                if stage in BAND_STAGES and not full:
                    kwargs["band"] = 16
                    if stage in BULGE_STAGES:
                        kwargs["chunk"] = 256
                scaling_cells.append(
                    make_cell(
                        step="scaling",
                        cell_id=f"scaling-{stage}-n{n}-{config_name}",
                        kind="dlinalg",
                        stage=stage,
                        scalar="f64",
                        n=n,
                        tile=64,
                        world_size=world_size,
                        ranks_per_node=ranks_per_node,
                        threads=1,
                        walltime=walltime,
                        **kwargs,
                        description="Strong scaling of the dlinalg benchmark stages.",
                        **common,
                    )
                )
    steps.append({"name": "scaling", "cells": scaling_cells})

    # 3. Tile size sweep.
    tile_cells: list[dict[str, Any]] = []
    tile_stages = (
        "reduction_to_band",
        "band_to_tridiagonal",
        "hermitian_eigensolver",
        "hermitian_generalized_eigensolver",
    )
    for stage in tile_stages:
        for tile in (32, 64, 128, 256):
            full = stage in FULL_SOLVER_STAGES
            kwargs = {}
            if stage in BAND_STAGES and not full:
                kwargs["band"] = 16
                if stage in BULGE_STAGES:
                    kwargs["chunk"] = 256
            tile_cells.append(
                make_cell(
                    step="tile",
                    cell_id=f"tile-{stage}-t{tile}",
                    kind="dlinalg",
                    stage=stage,
                    scalar="f64",
                    n=1024,
                    tile=tile,
                    world_size=4,
                    ranks_per_node=4,
                    threads=1,
                    walltime="00:30:00" if full else "00:15:00",
                    **kwargs,
                    description="Tile size sweep at fixed band width 16 for band stages.",
                    **common,
                )
            )
    steps.append({"name": "tile", "cells": tile_cells})

    # 4. Band width and bulge-chasing block width sweep, including thread_per_sweep.
    band_bulge_cells: list[dict[str, Any]] = []
    for band in (16, 32, 64, 128):
        band_bulge_cells.append(
            make_cell(
                step="band-bulge",
                cell_id=f"band-b{band}",
                kind="dlinalg",
                stage="band_to_tridiagonal",
                scalar="f64",
                n=1024,
                tile=128,
                band=band,
                chunk=256,
                world_size=4,
                ranks_per_node=4,
                threads=4,
                walltime="00:20:00",
                description="Band width sweep with the default 256-column bulge chunk.",
                **common,
            )
        )
    for chunk in (16, 32, 64, 128, 256, 512):
        band_bulge_cells.append(
            make_cell(
                step="band-bulge",
                cell_id=f"chunk-c{chunk}",
                kind="dlinalg",
                stage="band_to_tridiagonal",
                scalar="f64",
                n=1024,
                tile=128,
                band=16,
                chunk=chunk,
                world_size=4,
                ranks_per_node=4,
                threads=4,
                walltime="00:20:00",
                description="Bulge-chasing block width sweep at band width 16.",
                **common,
            )
        )
    for band in (16, 32, 64, 128):
        band_bulge_cells.append(
            make_cell(
                step="band-bulge",
                cell_id=f"tps-b{band}",
                kind="dlinalg",
                stage="thread_per_sweep",
                scalar="f64",
                n=1024,
                tile=128,
                band=band,
                world_size=1,
                ranks_per_node=1,
                threads=4,
                walltime="00:20:00",
                description="One-thread-per-sweep band-to-tridiagonal variant.",
                **common,
            )
        )
    steps.append({"name": "band-bulge", "cells": band_bulge_cells})

    # 5. Coordinator dedicated vs short-tasks, especially 4 and 8 threads/rank.
    coordinator_cells: list[dict[str, Any]] = []
    coordinator_stages = (
        "band_to_tridiagonal",
        "hermitian_eigensolver",
        "hermitian_generalized_eigensolver",
    )
    coordinator_configs = (
        ("w2-t4", 2, 2, 4),
        ("w2-t8", 2, 2, 8),
        ("w4-t4", 4, 4, 4),
    )
    for stage in coordinator_stages:
        for config_name, world_size, ranks_per_node, threads in coordinator_configs:
            for mode in COORDINATORS:
                full = stage in FULL_SOLVER_STAGES
                kwargs = {}
                if stage in BAND_STAGES and not full:
                    kwargs["band"] = 16
                    if stage in BULGE_STAGES:
                        kwargs["chunk"] = 256
                coordinator_cells.append(
                    make_cell(
                        step="coordinator",
                        cell_id=f"coord-{stage}-{config_name}-{mode}",
                        kind="dlinalg",
                        stage=stage,
                        scalar="f64",
                        n=1024,
                        tile=64,
                        world_size=world_size,
                        ranks_per_node=ranks_per_node,
                        threads=threads,
                        coordinator=mode,
                        walltime="00:30:00" if full else "00:15:00",
                        **kwargs,
                        description="Dedicated coordinator against a coordinator running short tasks.",
                        **common,
                    )
                )
    steps.append({"name": "coordinator", "cells": coordinator_cells})

    # 6. Scalar types for the full solvers.
    scalar_cells: list[dict[str, Any]] = []
    for stage in FULL_SOLVER_STAGES:
        for scalar in SCALARS:
            scalar_cells.append(
                make_cell(
                    step="scalars",
                    cell_id=f"scalar-{stage}-{scalar}",
                    kind="dlinalg",
                    stage=stage,
                    scalar=scalar,
                    n=512,
                    tile=64,
                    world_size=4,
                    ranks_per_node=4,
                    threads=1,
                    walltime="00:15:00",
                    description="Scalar type coverage of the full solvers.",
                    **common,
                )
            )
    steps.append({"name": "scalars", "cells": scalar_cells})

    # 7. External ScaLAPACK comparison: scaling.
    external_scaling: list[dict[str, Any]] = []
    external_configs = (
        ("r4-1n", 4, 4),
        ("r4-2n", 4, 2),
        ("r2-2n", 2, 1),
    )
    for stage in EXTERNAL_STAGES:
        for n in (512, 1024, 2048):
            for config_name, world_size, ranks_per_node in external_configs:
                external_scaling.append(
                    make_cell(
                        step="external-scaling",
                        cell_id=f"ext-scaling-{stage}-n{n}-{config_name}",
                        kind="external",
                        stage=stage,
                        scalar="f64",
                        n=n,
                        tile=64,
                        world_size=world_size,
                        ranks_per_node=ranks_per_node,
                        threads=1,
                        walltime="00:30:00" if n <= 1024 else "01:00:00",
                        coordinator="dedicated",
                        description="dlinalg against external ScaLAPACK with identical settings.",
                        **common,
                    )
                )
    steps.append({"name": "external-scaling", "cells": external_scaling})

    # 8. External ScaLAPACK comparison: tile/block and scalar coverage.
    external_settings: list[dict[str, Any]] = []
    for stage in EXTERNAL_STAGES:
        for tile in (32, 64, 128):
            external_settings.append(
                make_cell(
                    step="external-settings",
                    cell_id=f"ext-tile-{stage}-t{tile}",
                    kind="external",
                    stage=stage,
                    scalar="f64",
                    n=1024,
                    tile=tile,
                    world_size=4,
                    ranks_per_node=4,
                    threads=1,
                    walltime="00:30:00",
                    coordinator="dedicated",
                    description="External comparison tile/block size sweep.",
                    **common,
                )
            )
        for scalar in SCALARS:
            external_settings.append(
                make_cell(
                    step="external-settings",
                    cell_id=f"ext-scalar-{stage}-{scalar}",
                    kind="external",
                    stage=stage,
                    scalar=scalar,
                    n=512,
                    tile=64,
                    world_size=4,
                    ranks_per_node=4,
                    threads=1,
                    walltime="00:15:00",
                    coordinator="dedicated",
                    description="External comparison scalar type coverage.",
                    **common,
                )
            )
    steps.append({"name": "external-settings", "cells": external_settings})

    return steps


def estimate_rows(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for step in steps:
        cells = step["cells"]
        rows.append(
            {
                "step": step["name"],
                "cells": len(cells),
                "node_hours_upper_bound": round(step_node_hours(cells), 3),
            }
        )
    rows.append(
        {
            "step": "total",
            "cells": sum(row["cells"] for row in rows),
            "node_hours_upper_bound": round(
                sum(row["node_hours_upper_bound"] for row in rows), 3
            ),
        }
    )
    return rows


def sbatch_command(
    cell: dict[str, Any],
    *,
    cell_path: pathlib.Path,
    out_root: str,
    dlinalg_binary: str | None,
    external_driver: str | None,
    job_script: pathlib.Path = JOB_SCRIPT,
) -> str:
    resources = cell["resources"]
    expanded_out_root = os.path.expanduser(os.path.expandvars(out_root))
    scripts_dir = pathlib.Path(job_script).resolve().parent
    env = [
        f"DLINALG_JOB_SCRIPTS_DIR={shlex.quote(str(scripts_dir))}",
        f"DLINALG_OUT_ROOT={shlex.quote(expanded_out_root)}",
    ]
    if dlinalg_binary:
        env.append(f"DLINALG_BINARY={shlex.quote(dlinalg_binary)}")
    else:
        env.append('DLINALG_BINARY="$DLINALG_BINARY"')
    if cell["kind"] == "external":
        if external_driver:
            env.append(f"DLINALG_EXTERNAL_DRIVER={shlex.quote(external_driver)}")
        else:
            env.append('DLINALG_EXTERNAL_DRIVER="$DLINALG_EXTERNAL_DRIVER"')
    args = [
        "sbatch",
        f"--job-name=dl-{cell['cell_id']}",
        f"--nodes={resources['nodes']}",
        f"--ntasks={resources['world_size']}",
        f"--ntasks-per-node={resources['ranks_per_node']}",
        f"--cpus-per-task={resources['cpus_per_task']}",
        f"--time={resources['walltime']}",
    ]
    if resources.get("exclusive"):
        args.append("--exclusive")
    if resources.get("partition"):
        args.append(f"--partition={resources['partition']}")
    args.extend([str(job_script), str(cell_path)])
    return " ".join(env) + " " + shlex.join(args)


def check_shell_scripts() -> None:
    proc = subprocess.run(
        ["bash", "-n", str(JOB_SCRIPT)],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"bash -n {JOB_SCRIPT} failed: {proc.stderr.strip()}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dry-run and materialize the #14 eigensolver Slurm job plan."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan, estimates and sbatch commands without writing (default).",
    )
    parser.add_argument(
        "--write",
        type=pathlib.Path,
        default=None,
        metavar="DIR",
        help="Write cell JSON specs, manifest, estimate and submit commands to DIR.",
    )
    parser.add_argument(
        "--plan-dir",
        default=DEFAULT_PLAN_DIR,
        help="Directory where cell JSON specs live or will be written.",
    )
    parser.add_argument(
        "--out-root",
        default=os.environ.get("DLINALG_OUT_ROOT", DEFAULT_OUT_ROOT),
        help="Result root passed to the Slurm jobs.",
    )
    parser.add_argument(
        "--steps",
        default=None,
        help="Comma-separated step names to include (default: all, smoke first).",
    )
    parser.add_argument(
        "--partition",
        default=os.environ.get("DLINALG_SLURM_PARTITION", ""),
        help="Slurm partition to pass to sbatch (optional).",
    )
    parser.add_argument(
        "--launcher-template",
        default=DEFAULT_LAUNCHER_TEMPLATE,
        help="MPI launcher prefix template; supports {world_size}, {ranks_per_node}, "
        "{nodes}, {threads}, {cpus_per_task}.",
    )
    parser.add_argument("--dlinalg-binary", default=os.environ.get("DLINALG_BINARY"))
    parser.add_argument(
        "--external-driver", default=os.environ.get("DLINALG_EXTERNAL_DRIVER")
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the estimate and manifest as JSON instead of text.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run and args.write is not None:
        print("error: --dry-run and --write are mutually exclusive", file=sys.stderr)
        return 2
    check_shell_scripts()
    steps = build_steps(
        launcher_template=args.launcher_template,
        partition=args.partition or None,
    )
    if args.steps:
        wanted = [name.strip() for name in args.steps.split(",") if name.strip()]
        known = {step["name"] for step in steps}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            print(f"error: unknown step(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        steps = [step for step in steps if step["name"] in wanted]
        if steps and steps[0]["name"] != "smoke" and "smoke" in wanted:
            steps.sort(key=lambda step: step["name"] != "smoke")

    plan_dir = pathlib.Path(
        os.path.expanduser(os.path.expandvars(str(args.write or args.plan_dir)))
    )
    estimate = estimate_rows(steps)

    if args.write:
        plan_dir.mkdir(parents=True, exist_ok=True)
        manifest_cells = []
        command_lines = []
        for step in steps:
            step_dir = plan_dir / "cells" / step["name"]
            step_dir.mkdir(parents=True, exist_ok=True)
            for cell in step["cells"]:
                cell_path = step_dir / f"{cell['cell_id']}.json"
                cell_path.write_text(json.dumps(cell, indent=2, sort_keys=True) + "\n")
                manifest_cells.append(
                    {
                        "cell_id": cell["cell_id"],
                        "step": step["name"],
                        "kind": cell["kind"],
                        "path": str(cell_path.resolve()),
                        "resources": cell["resources"],
                        "settings": cell["settings"],
                        "node_hours_upper_bound": round(cell_node_hours(cell), 6),
                    }
                )
                command_lines.append(
                    sbatch_command(
                        cell,
                        cell_path=cell_path.resolve(),
                        out_root=args.out_root,
                        dlinalg_binary=args.dlinalg_binary,
                        external_driver=args.external_driver,
                    )
                )
        (plan_dir / "manifest.json").write_text(
            json.dumps({"steps": estimate, "cells": manifest_cells}, indent=2) + "\n"
        )
        (plan_dir / "estimate.json").write_text(json.dumps(estimate, indent=2) + "\n")
        (plan_dir / "submit-commands.txt").write_text(
            "\n".join(command_lines) + "\n"
        )

    if args.json:
        payload = {"estimate": estimate}
        if args.write:
            payload["manifest"] = str((plan_dir / "manifest.json").resolve())
        print(json.dumps(payload, indent=2))
        return 0

    print("Node-hours are upper bounds from wall-time limits, not measured runtimes.")
    print(f"{'step':<20} {'cells':>6} {'node-hours (upper bound)':>26}")
    for row in estimate:
        print(
            f"{row['step']:<20} {row['cells']:>6} "
            f"{row['node_hours_upper_bound']:>26.3f}"
        )
    if args.write:
        print(f"\nwrote cell specs and manifest under {plan_dir.resolve()}")
    else:
        print("\nDRY RUN: no cell files written; use --write DIR to materialize them.")

    print("\nCells and sbatch commands:")
    for step in steps:
        print(f"\n[{step['name']}]")
        for cell in step["cells"]:
            cell_path = (
                plan_dir / "cells" / step["name"] / f"{cell['cell_id']}.json"
            ).resolve()
            command = sbatch_command(
                cell,
                cell_path=cell_path,
                out_root=args.out_root,
                dlinalg_binary=args.dlinalg_binary,
                external_driver=args.external_driver,
            )
            print(f"  # {cell['description']}")
            print(f"  # upper bound: {cell_node_hours(cell):.3f} node-hours")
            print(f"  {command}")
    print("\nNo Slurm job was submitted and no measurement was run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
