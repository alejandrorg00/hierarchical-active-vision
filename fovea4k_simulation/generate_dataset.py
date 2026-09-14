#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate AP-CLTT sensorimotor datasets with the unified online simulator.

Run this with a Python environment that provides Blender's ``bpy`` module.
The output layout is consumed directly by ``apcltt/datasets/fov_saccade.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scene.render import render_camera_motion_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "configs" / "datagen_online.json",
    )
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--dataset-type", default="toys")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--azimuths", type=float, nargs="+", default=[315.0])
    parser.add_argument("--elevations", type=float, nargs="+", default=[30.0])
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--clean-output", action="store_true")
    return parser.parse_args()


def discover_objects(root: Path, index_json: Path | None) -> list[Path]:
    root = root.expanduser().resolve()
    if index_json is not None:
        with index_json.expanduser().open("r", encoding="utf-8") as file:
            index = json.load(file)
        objects = []
        for category, relative_paths in index.items():
            for relative_path in relative_paths:
                path = root / category / relative_path
                candidates = [path]
                if path.suffix.lower() not in {".blend", ".obj"}:
                    candidates = [path.with_suffix(".blend"), path.with_suffix(".obj")]
                resolved = next((candidate for candidate in candidates if candidate.exists()), None)
                if resolved is not None:
                    objects.append(resolved)
        if objects:
            return sorted(objects)
    objects = sorted(
        [*root.rglob("*.blend"), *root.rglob("*.obj")]
    )
    if not objects:
        raise FileNotFoundError(f"No .blend or .obj objects found under {root}")
    return objects


def object_metadata(path: Path, root: Path, dataset_type: str) -> tuple[str, str]:
    relative = path.resolve().relative_to(root.resolve())
    parts = relative.parts
    if dataset_type == "toys" and len(parts) >= 3:
        return parts[-3], parts[-2]
    if dataset_type == "shapenet" and len(parts) >= 3:
        return parts[-3], parts[-2]
    if dataset_type == "modelnet" and len(parts) >= 2:
        return parts[-2], path.stem
    return (parts[-2] if len(parts) >= 2 else "unknown", path.stem)


def view_id(elevation: float, azimuth: float) -> str:
    return f"rot_el{elevation:+05.1f}_az{azimuth:+05.1f}"


def simulation_kwargs(config: dict, gpu: int, samples_override: int | None) -> dict:
    render = config["render_parameters"]
    light = config["light_parameters"]
    camera = config["DVS_camera"]
    simulation = config["Simulation"]
    attention = config["attention_parameters"]
    foveation = config["foveation_parameters"]

    samples = render["render_samples"] if samples_override is None else samples_override
    return {
        "num_frames": int(simulation["num_frames"]),
        "fps": int(simulation["fps"]),
        "resolution": int(render["resolution"]),
        "samples": int(samples),
        "use_gpu": render.get("rendering_device", "GPU").upper() == "GPU",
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
        "save_rgb_frames": False,
        "save_object_masks": False,
        "save_debug": False,
        "show_windows": False,
    }


def main() -> int:
    args = parse_args()
    with args.config.expanduser().open("r", encoding="utf-8") as file:
        config = json.load(file)

    root = args.objects_dir.expanduser().resolve()
    objects = discover_objects(root, args.index_json)
    end = len(objects) if args.end is None else min(int(args.end), len(objects))
    selected = objects[max(0, int(args.start)) : end]

    sweep_name = f"sweep_{args.seed:05d}"
    sweep_root = args.output_root.expanduser().resolve() / sweep_name
    sweep_root.mkdir(parents=True, exist_ok=True)
    common_kwargs = simulation_kwargs(config, args.gpu, args.samples)

    rows = []
    for offset, object_path in enumerate(selected, start=max(0, int(args.start))):
        object_id = f"obj_{offset:05d}"
        category, sample = object_metadata(object_path, root, args.dataset_type)
        for elevation in args.elevations:
            for azimuth in args.azimuths:
                current_view = view_id(elevation, azimuth)
                run_dir = sweep_root / object_id / current_view
                started = datetime.now(timezone.utc).isoformat()
                start_time = time.perf_counter()
                status = "ok"
                error = ""
                try:
                    render_camera_motion_sequence(
                        object_path=object_path,
                        output_dir=run_dir,
                        dataset_type=args.dataset_type,
                        object_azimuth_deg=float(azimuth),
                        object_elevation_deg=float(elevation),
                        clean_output=bool(args.clean_output),
                        seed=int(args.seed),
                        **common_kwargs,
                    )
                except Exception as exc:
                    status = "failed"
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"[failed] {object_id} {current_view}: {error}")

                rows.append(
                    {
                        "sweep_name": sweep_name,
                        "dataset_type": args.dataset_type,
                        "status": status,
                        "seed": args.seed,
                        "object_id": object_id,
                        "objrct_category": category,
                        "object_sample": sample,
                        "view_id": current_view,
                        "elevation_deg": float(elevation),
                        "azimut_deg": float(azimuth),
                        "runtime_s": f"{time.perf_counter() - start_time:.4f}",
                        "started_at_utc": started,
                        "error": error,
                    }
                )

    metadata_path = sweep_root / (
        f"metadata_{max(0, int(args.start)):05d}_{end:05d}_seed{args.seed}.csv"
    )
    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    failures = sum(row["status"] != "ok" for row in rows)
    print(f"Metadata: {metadata_path}")
    print(f"Runs: {len(rows)}, failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
