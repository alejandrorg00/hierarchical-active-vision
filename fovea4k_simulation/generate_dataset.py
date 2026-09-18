#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 18/09/2026

Generate FOVEA-4K with the unified callable online simulator.

Direct-function equivalent of the original fovea4k-simulator wrapper.py:
the sweep logic is kept, but render_camera_motion_sequence() is called
directly instead of launching simulation_online.py through subprocess.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


# ============================================================================
# Project paths
# ============================================================================

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scene.render import render_camera_motion_sequence


# ============================================================================
# Defaults
# ============================================================================

DEFAULT_OBJECTS_DIR = (
    PROJECT_DIR / "data" / "objects" / "toys4k_blend_files"
)

# Lightweight default while validating the unified simulator.
DEFAULT_INDEX_JSON = (
    PROJECT_DIR / "data" / "jsons" / "toys_dict_example_airplane.json"
)

# Full FOVEA-4K generation:
# DEFAULT_INDEX_JSON = (
#     PROJECT_DIR / "data" / "jsons" / "toys_dict.json"
# )

DEFAULT_SWEEP_ROOT = PROJECT_DIR / "out" / "example"

# Full FOVEA-4K generation:
# DEFAULT_SWEEP_ROOT = PROJECT_DIR / "out"

DEFAULT_PARAM_PATH = PROJECT_DIR / "datagen_on_params.json"

DEFAULT_AZIMUTHS = (315.0,)
DEFAULT_ELEVATIONS = (30.0,)
DEFAULT_GPU = 0
DEFAULT_SEED = 0


# ============================================================================
# CLI
# ============================================================================

def resolve_sweep_name(seed: int) -> str:
    return f"sweep_{seed:05d}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FOVEA-4K generation over an indexed object set."
    )
    parser.add_argument("--start", type=int, default=0,
                        help="First object index to process.")
    parser.add_argument("--end", type=int, default=None,
                        help="Exclusive upper bound of the object range.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Simulation seed; also determines the default sweep name.")
    parser.add_argument("--gpu", type=int, default=DEFAULT_GPU,
                        help="GPU index used for Cycles rendering.")
    parser.add_argument("--sweep_root", default=str(DEFAULT_SWEEP_ROOT),
                        help="Parent output directory; FOVEA-4K/sweep_<seed> is created inside it.")
    parser.add_argument("--objects_dir", default=str(DEFAULT_OBJECTS_DIR),
                        help="Root directory containing the 3D object files.")
    parser.add_argument("--index_json", default=str(DEFAULT_INDEX_JSON),
                        help="Dataset index JSON. Use an empty string to disable it.")
    parser.add_argument("--param_path", default=str(DEFAULT_PARAM_PATH),
                        help="Simulation parameter JSON.")
    parser.add_argument("--dataset_type", default="toys",
                        help="Dataset convention: toys, modelnet, or shapenet.")
    parser.add_argument("--azimuths", type=float, nargs="+",
                        default=list(DEFAULT_AZIMUTHS),
                        help="One or more initial object azimuths in degrees.")
    parser.add_argument("--elevations", type=float, nargs="+",
                        default=list(DEFAULT_ELEVATIONS),
                        help="One or more initial object elevations in degrees.")
    parser.add_argument("--sweep_name", default=None,
                        help="Optional explicit sweep directory name.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Save RGB frames, full event stream/event visualization, "
            "attention visualization, GIFs, and initial-fixation report."
        ),
    )

    # Same Blender-style '--' compatibility as the original wrapper.
    if argv is not None:
        parse_argv = argv
    elif "--" in sys.argv:
        parse_argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        parse_argv = sys.argv[1:]

    args, unknown = parser.parse_known_args(parse_argv)
    if unknown:
        print(f"[generate_dataset] Ignoring unknown arguments: {unknown}")
    return args


# ============================================================================
# Paths and object indexing
# ============================================================================

def resolve_existing_dir(raw_path: str | Path) -> Path:
    candidate = Path(raw_path).expanduser()
    probes = [candidate]

    if not candidate.is_absolute():
        probes.extend([PROJECT_DIR / candidate, Path.cwd() / candidate])

    for path in probes:
        if path.exists() and path.is_dir():
            return path.resolve()

    raise FileNotFoundError(f"Objects directory not found: {raw_path}")


def resolve_existing_file(raw_path: str | Path) -> Path:
    candidate = Path(raw_path).expanduser()
    probes = [candidate]

    if not candidate.is_absolute():
        probes.extend([PROJECT_DIR / candidate, Path.cwd() / candidate])

    for path in probes:
        if path.exists() and path.is_file():
            return path.resolve()

    raise FileNotFoundError(f"File not found: {raw_path}")


def discover_objects(objects_dir: Path, index_json: str | Path | None) -> list[Path]:
    """Use the same indexed-object convention as the original wrapper."""

    if index_json and str(index_json).strip():
        index_path = resolve_existing_file(index_json)

        with index_path.open("r", encoding="utf-8") as file:
            data_dict = json.load(file)

        objects: list[Path] = []

        for category, relative_paths in data_dict.items():
            for relative_path in relative_paths:
                path = objects_dir / category / relative_path

                if path.suffix.lower() not in {".blend", ".obj"}:
                    blend_path = path.with_suffix(".blend")
                    obj_path = path.with_suffix(".obj")
                    path = blend_path if blend_path.exists() else obj_path

                if path.exists() and path.is_file():
                    objects.append(path)
                else:
                    print(f"[generate_dataset] Skipping missing indexed object: {path}")

        if not objects:
            raise RuntimeError(
                f"No valid objects found from index JSON: {index_path}"
            )

        # Match wrapper.py.
        return sorted(objects)

    objects = sorted([
        *objects_dir.rglob("*.blend"),
        *objects_dir.rglob("*.obj"),
    ])

    if not objects:
        raise RuntimeError(
            f"No .blend or .obj files found under: {objects_dir}"
        )

    return objects


def get_id_info(
    object_path: Path,
    dataset_type: str,
    objects_root: Path,
) -> tuple[str, str, str]:
    relative = object_path.resolve().relative_to(objects_root.resolve())
    parts = relative.parts

    if dataset_type == "toys":
        if len(parts) < 3:
            return "unknown", object_path.stem, object_path.stem
        return parts[-3], parts[-2], object_path.stem

    if dataset_type == "modelnet":
        if len(parts) < 2:
            return "unknown", object_path.stem, object_path.stem
        return parts[-2], object_path.stem, object_path.stem

    if dataset_type == "shapenet":
        if len(parts) < 3:
            return "unknown", object_path.stem, object_path.stem
        return parts[-3], parts[-2], object_path.stem

    if len(parts) >= 2:
        return parts[-2], object_path.stem, object_path.stem

    return "unknown", object_path.stem, object_path.stem


def make_obj_id(index: int) -> str:
    # One-based FOVEA-4K IDs: obj_00001, obj_00002, ...
    return f"obj_{index:05d}"


def format_rot_folder(elevation: float, azimuth: float) -> str:
    return f"rot_el{elevation:+05.1f}_az{azimuth:+05.1f}"


# ============================================================================
# Parameter mapping
# ============================================================================

def simulation_kwargs(config: dict, gpu: int, debug: bool) -> dict:
    """Translate datagen_on_params.json into render_camera_motion_sequence()."""

    render = config["render_parameters"]
    light = config["light_parameters"]
    camera = config["DVS_camera"]
    simulation = config["Simulation"]
    attention = config["attention_parameters"]
    foveation = config["foveation_parameters"]

    return {
        "num_frames": int(simulation["num_frames"]),
        "fps": int(simulation["fps"]),

        "resolution": int(render["resolution"]),
        "samples": int(render["render_samples"]),
        "use_gpu": str(render.get("rendering_device", "GPU")).upper() == "GPU",
        "gpu_index": int(gpu),

        "camera_position": tuple(camera["position_world"]),
        "focal_length": float(camera["focal_length"]),
        "sensor_width_mm": float(camera["sensor_width_mm"]),

        "light_location": tuple(light["area_light_location"]),
        "light_size": float(light["area_size_x"]),
        "light_strength": float(light["area_strength"]),
        "light_temperature": float(light["light_temperature"]),

        "drift_sigma_deg": tuple(camera["drift_sigma_deg"]),
        "microsaccade_rate_hz": float(camera["microsaccade_rate_hz"]),
        "microsaccade_amp_deg": tuple(camera["microsaccade_amp_deg"]),
        "microsaccade_dur_ms": tuple(camera["microsaccade_dur_ms"]),

        "dvs_th_pos": float(camera["dvs_th_pos"]),
        "dvs_th_neg": float(camera["dvs_th_neg"]),
        "dvs_th_noise": float(camera["dvs_th_noise"]),
        "dvs_latency_us": float(camera["dvs_latency"]),
        "dvs_tau_us": float(camera["dvs_tau"]),
        "dvs_jitter_us": float(camera["dvs_jitter"]),
        "dvs_background_rate_on": float(camera["dvs_background_rate_on"]),
        "dvs_background_rate_off": float(camera["dvs_background_rate_off"]),
        "dvs_refractory_us": float(camera["dvs_refractory"]),

        "attention_size_krn": int(attention["size_krn"]),
        "attention_r0": float(attention["r0"]),
        "attention_rho": float(attention["rho"]),
        "attention_theta_pi": float(attention["theta"]),
        "attention_n_thetas": int(attention["n_thetas"]),
        "attention_thick": float(attention["thick"]),
        "attention_filter_resize": tuple(attention["fltr_resize_perc"]),
        "attention_offset": tuple(attention["offset"]),
        "attention_num_pyr": int(attention["num_pyr"]),
        "attention_tau_mem": float(attention["tau_mem"]),
        "attention_stride": int(attention["stride"]),
        "attention_out_ch": int(attention["out_ch"]),
        "attention_beta": float(attention["beta"]),
        "attention_mode": "bottom_up",

        "fixation_time_s": float(attention["fixation_time"]),
        "saccade_time_s": float(attention["saccade_time"]),

        "fov_percent": float(foveation["fov_percent"]),
        "foveation_sigma0": float(foveation["sigma0"]),
        "foveation_sigma_max": float(foveation["sigma_max"]),
        "foveation_scales": int(foveation["scales"]),
        "foveation_black_sigma": float(foveation["sigmab"]),

        "event_buffer_size": int(simulation["ev_buffer"]),
        "event_display_buffer_us": int(simulation["evDisplay_buffer"]),
        "event_display_render": int(simulation["evDisplay_render"]),

        "simulate_dvs": True,
        "simulate_attention": True,
        "simulate_foveation": True,

        # New explicit output controls replacing the old monolithic debug flag.
        "save_rgb_frames": bool(debug),
        "save_events": bool(debug),
        "save_attention": bool(debug),
        "save_gifs": bool(debug),
        "save_initial_fixation": bool(debug),
        "show_windows": True,
    }


# ============================================================================
# Main sweep
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    param_path = resolve_existing_file(args.param_path)
    with param_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    objects_dir = resolve_existing_dir(args.objects_dir)
    objects_all = discover_objects(objects_dir, args.index_json)

    start = max(0, int(args.start))
    end = (
        len(objects_all)
        if args.end is None
        else min(int(args.end), len(objects_all))
    )

    if end < start:
        raise ValueError(f"Invalid object range [{start}, {end}).")

    objects = objects_all[start:end]

    sweep_root = Path(args.sweep_root).expanduser()
    if not sweep_root.is_absolute():
        sweep_root = PROJECT_DIR / sweep_root
    sweep_root = sweep_root.resolve()

    sweep_name = args.sweep_name or resolve_sweep_name(int(args.seed))

    # Same external hierarchy as fovea4k-simulator/wrapper.py.
    sweep_dir = sweep_root / "FOVEA-4K" / sweep_name
    sweep_dir.mkdir(parents=True, exist_ok=True)

    common_kwargs = simulation_kwargs(
        config=config,
        gpu=args.gpu,
        debug=args.debug,
    )

    print(f"[generate_dataset] objects_dir={objects_dir}")
    print(f"[generate_dataset] index_json={args.index_json}")
    print(f"[generate_dataset] param_path={param_path}")
    print(
        f"[generate_dataset] objects_total={len(objects_all)} "
        f"selected=[{start}:{end}] -> {len(objects)}"
    )
    print(f"[generate_dataset] sweep_dir={sweep_dir}")
    print(f"[generate_dataset] python={sys.executable}")
    print(f"[generate_dataset] debug={bool(args.debug)}")

    fieldnames = [
        "sweep_name",
        "dataset_type",
        "status",
        "seed",
        "object_id",
        "objrct_category",
        "object_sample",
        "view_id",
        "elevation_deg",
        "azimut_deg",
        "runtime_s",
        "started_at_utc",
    ]

    run_rows: list[dict] = []

    # IDs stay tied to global index:
    # start=0 -> obj_00001; start=1 -> obj_00002; ...
    for local_idx, object_path in enumerate(objects, start=1):
        global_index = start + local_idx
        object_id = make_obj_id(global_index)

        category, object_sample, _object_name = get_id_info(
            object_path,
            args.dataset_type,
            objects_dir,
        )

        for azimuth in args.azimuths:
            for elevation in args.elevations:
                current_view = format_rot_folder(
                    float(elevation),
                    float(azimuth),
                )

                # Direct function call needs the final object/view output folder.
                run_dir = sweep_dir / object_id / current_view

                started_at = datetime.now(timezone.utc).isoformat()
                start_time = time.perf_counter()
                status = "ok"

                print(
                    f"[generate_dataset] {object_id} {current_view} "
                    f"-> {object_path}"
                )

                try:
                    render_camera_motion_sequence(
                        object_path=object_path,
                        output_dir=run_dir,
                        dataset_type=args.dataset_type,
                        object_azimuth_deg=float(azimuth),
                        object_elevation_deg=float(elevation),
                        clean_output=True,
                        seed=int(args.seed),
                        **common_kwargs,
                    )
                except Exception as exc:
                    status = "failed"
                    print(
                        f"[failed] {object_id} {current_view}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                runtime_s = time.perf_counter() - start_time

                run_rows.append(
                    {
                        "sweep_name": sweep_name,
                        "dataset_type": args.dataset_type,
                        "status": status,
                        "seed": int(args.seed),
                        "object_id": object_id,
                        "objrct_category": category,
                        "object_sample": object_sample,
                        "view_id": current_view,
                        "elevation_deg": float(elevation),
                        "azimut_deg": float(azimuth),
                        "runtime_s": f"{runtime_s:.4f}",
                        "started_at_utc": started_at,
                    }
                )

    metadata_name = (
        f"metadata_{start:05d}_{end:05d}_seed{int(args.seed)}.csv"
    )
    metadata_path = sweep_dir / metadata_name

    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(run_rows)

    ok = sum(row["status"] == "ok" for row in run_rows)
    failed = len(run_rows) - ok

    print(f"Sweep complete: {sweep_name}")
    print(f"Runs: {len(run_rows)}, ok: {ok}, failed: {failed}")
    print(f"Metadata: {metadata_path}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
