#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 18/09/2026

Generate the hierarchical-active-vision closed-loop TEST dataset.

Each object:
    original FOVEA-4K test foveation #102
        -> 25 real observed foveations
        -> 24 top-down selected saccades

The controller:
    bottom-up distribution
        -> sample K candidates
        -> AP-CLTT seeds 0/1/2 independently predict future target-space latents
        -> matching MLP C_y decoders produce semantic evidence
        -> each seed combines predicted evidence with accumulated REAL-observation history
        -> probabilities are averaged across seeds
        -> execute strict minimum hypothetical accumulated-belief entropy

Important:
    model seeds are a fixed ensemble configured in td_test_params.json.
    --sim-seed controls only simulator / bottom-up candidate sampling RNG.

Examples
--------
Default mini run:
    python closed_loop_test.py

Small inter-object, simulation seed 1:
    python closed_loop_test.py --split small --model-split inter_object --sim-seed 1

Full retained test set, simulation seed 2:
    python closed_loop_test.py --split test --model-split inter_object --sim-seed 2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


# ============================================================================
# Repository paths
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scene.render import render_camera_motion_sequence

OBJECTS_DIR = Path(r"H:\Desktop\Github\fovea4k-simulator\data\objects\toys4k_blend_files")
# OBJECTS_DIR = (
#     REPO_ROOT
#     / "fovea4k_simulation"
#     / "data"
#     / "objects"
#     / "toys4k_blend_files"
# )

METADATA_DIR = (
    REPO_ROOT
    / "apcltt"
    / "metadata_split"
)

SPLIT_PATHS = {
    "mini": METADATA_DIR / "object_split_mini.csv",
    "small": METADATA_DIR / "object_split_small.csv",
    "test": METADATA_DIR / "object_split.csv",
}

INIT_102_PATH = (
    METADATA_DIR
    / "object_split_102_init.csv"
)

DEFAULT_PARAMS = (
    REPO_ROOT
    / "td_test_params.json"
)

DEFAULT_OUTPUT_ROOT = REPO_ROOT / "out"


# ============================================================================
# CLI
# ============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate top-down closed-loop test sequences."
    )

    parser.add_argument(
        "--split",
        choices=("mini", "small", "test"),
        default="mini",
        help=(
            "Object set: mini=10, small=100, "
            "test=full retained test set."
        ),
    )

    parser.add_argument(
        "--model-split",
        "--model",
        dest="model_split",
        choices=("inter_object", "intra_object"),
        default="inter_object",
        help="AP-CLTT/C_y model family.",
    )

    parser.add_argument(
        "--sim-seed",
        "--seed",
        dest="sim_seed",
        type=int,
        default=0,
        help=(
            "Simulator / bottom-up candidate sampling seed. "
            "Model seeds are fixed by top_down_controller.model_seeds."
        ),
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU index for Cycles and CUDA inference.",
    )

    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS,
        help="Closed-loop simulation + top-down controller JSON.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Parent output directory.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Also save full RGB frames, global event visualization, "
            "attention visualization, GIFs, and initial-fixation report."
        ),
    )

    parser.add_argument(
        "--show-windows",
        action="store_true",
        help="Show interactive OpenCV/EventDisplay windows.",
    )

    parser.add_argument(
        "--object-id",
        type=str,
        default=None,
        help=(
            "Optional single object ID (e.g. obj_01613) for a quick "
            "closed-loop check before running the whole split."
        ),
    )

    parser.add_argument(
        "--max-objects",
        type=int,
        default=None,
        help=(
            "Optional cap on the number of objects after split/object filtering."
        ),
    )

    return parser.parse_args(argv)


# ============================================================================
# Helpers
# ============================================================================

def load_json(path: Path) -> dict:
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path: Path) -> list[dict]:
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def normalize_object_id(value: str) -> str:
    match = re.search(r"(\d+)", str(value))

    if match is None:
        raise ValueError(f"Invalid object ID: {value}")

    return f"obj_{int(match.group(1)):05d}"


def resolve_object_path(row: dict) -> Path:
    category = str(row["object_category"]).strip()
    object_no = str(row["object_no"]).strip()

    folder = OBJECTS_DIR / category / object_no

    candidates = [
        folder / f"{object_no}.blend",
        folder / f"{object_no}.obj",
    ]

    for path in candidates:
        if path.is_file():
            return path.resolve()

    raise FileNotFoundError(
        "Object file not found. Tried:\n"
        + "\n".join(str(path) for path in candidates)
    )


def resolve_models(
    model_split: str,
    model_seeds: list[int],
    controller: dict,
) -> tuple[Path, list[Path], list[Path]]:
    """Resolve one AP checkpoint and one matching MLP C_y per model seed."""

    models_dir = (
        REPO_ROOT
        / "apcltt"
        / "result_models"
        / model_split
    )

    ap_template = str(
        controller["apcltt_checkpoint_template"]
    )

    cy_template = str(
        controller["cy_checkpoint_template"]
    )

    checkpoint_paths = []
    cy_paths = []

    for seed in model_seeds:
        checkpoint_path = (
            models_dir
            / ap_template.format(seed=int(seed))
        )

        cy_path = (
            models_dir
            / cy_template.format(seed=int(seed))
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "AP-CLTT checkpoint not found "
                f"for model seed {seed}:\n"
                f"{checkpoint_path}"
            )

        if not cy_path.is_file():
            raise FileNotFoundError(
                "MLP C_y checkpoint not found "
                f"for model seed {seed}:\n"
                f"{cy_path}"
            )

        checkpoint_paths.append(
            checkpoint_path.resolve()
        )

        cy_paths.append(
            cy_path.resolve()
        )

    if len(checkpoint_paths) < 2:
        raise ValueError(
            "The ensemble controller requires at least two model seeds."
        )

    return (
        models_dir.resolve(),
        checkpoint_paths,
        cy_paths,
    )


def resolve_device(
    configured_device: str,
    gpu: int,
) -> str:
    device = str(configured_device).strip()

    if device == "cuda":
        return f"cuda:{int(gpu)}"

    return device


def validate_sequence_length(config: dict) -> None:
    simulation = config["Simulation"]
    attention = config["attention_parameters"]

    n_foveations = int(
        simulation.get("n_foveations", 25)
    )

    fps = int(simulation["fps"])

    fixation_frames = int(
        round(
            float(attention["fixation_time"])
            * fps
        )
    )

    saccade_frames = int(
        round(
            float(attention["saccade_time"])
            * fps
        )
    )

    expected_frames = (
        1
        + n_foveations * fixation_frames
        + (n_foveations - 1) * saccade_frames
    )

    configured_frames = int(
        simulation["num_frames"]
    )

    if configured_frames != expected_frames:
        raise ValueError(
            "Inconsistent closed-loop duration: "
            f"n_foveations={n_foveations}, "
            f"fixation_frames={fixation_frames}, "
            f"saccade_frames={saccade_frames} "
            f"requires num_frames={expected_frames}, "
            f"but config contains {configured_frames}."
        )


def simulation_kwargs(
    config: dict,
    controller: dict,
    gpu: int,
    debug: bool,
    show_windows: bool,
    checkpoint_paths: list[Path],
    cy_paths: list[Path],
) -> dict:
    render = config["render_parameters"]
    light = config["light_parameters"]
    camera = config["DVS_camera"]
    simulation = config["Simulation"]
    attention = config["attention_parameters"]
    foveation = config["foveation_parameters"]

    return {
        "num_frames":
            int(simulation["num_frames"]),

        "fps":
            int(simulation["fps"]),

        "resolution":
            int(render["resolution"]),

        "samples":
            int(render["render_samples"]),

        "use_gpu":
            str(
                render.get(
                    "rendering_device",
                    "GPU",
                )
            ).upper() == "GPU",

        "gpu_index":
            int(gpu),

        "camera_position":
            tuple(camera["position_world"]),

        "focal_length":
            float(camera["focal_length"]),

        "sensor_width_mm":
            float(camera["sensor_width_mm"]),

        "light_location":
            tuple(light["area_light_location"]),

        "light_size":
            float(light["area_size_x"]),

        "light_strength":
            float(light["area_strength"]),

        "light_temperature":
            float(light["light_temperature"]),

        "drift_sigma_deg":
            tuple(camera["drift_sigma_deg"]),

        "microsaccade_rate_hz":
            float(camera["microsaccade_rate_hz"]),

        "microsaccade_amp_deg":
            tuple(camera["microsaccade_amp_deg"]),

        "microsaccade_dur_ms":
            tuple(camera["microsaccade_dur_ms"]),

        "dvs_th_pos":
            float(camera["dvs_th_pos"]),

        "dvs_th_neg":
            float(camera["dvs_th_neg"]),

        "dvs_th_noise":
            float(camera["dvs_th_noise"]),

        "dvs_latency_us":
            float(camera["dvs_latency"]),

        "dvs_tau_us":
            float(camera["dvs_tau"]),

        "dvs_jitter_us":
            float(camera["dvs_jitter"]),

        "dvs_background_rate_on":
            float(
                camera[
                    "dvs_background_rate_on"
                ]
            ),

        "dvs_background_rate_off":
            float(
                camera[
                    "dvs_background_rate_off"
                ]
            ),

        "dvs_refractory_us":
            float(camera["dvs_refractory"]),

        "attention_size_krn":
            int(attention["size_krn"]),

        "attention_r0":
            float(attention["r0"]),

        "attention_rho":
            float(attention["rho"]),

        "attention_theta_pi":
            float(attention["theta"]),

        "attention_n_thetas":
            int(attention["n_thetas"]),

        "attention_thick":
            float(attention["thick"]),

        "attention_filter_resize":
            tuple(
                attention[
                    "fltr_resize_perc"
                ]
            ),

        "attention_offset":
            tuple(attention["offset"]),

        "attention_num_pyr":
            int(attention["num_pyr"]),

        "attention_tau_mem":
            float(attention["tau_mem"]),

        "attention_stride":
            int(attention["stride"]),

        "attention_out_ch":
            int(attention["out_ch"]),

        "attention_beta":
            float(attention["beta"]),

        # Top-down controller
        "attention_mode":
            str(controller["attention_mode"]),

        "attention_num_candidates":
            int(
                controller[
                    "attention_num_candidates"
                ]
            ),

        "apcltt_checkpoints":
            list(checkpoint_paths),

        "cy_checkpoints":
            list(cy_paths),

        "apcltt_device":
            resolve_device(
                controller.get(
                    "apcltt_device",
                    "cuda",
                ),
                gpu,
            ),

        "fixation_time_s":
            float(attention["fixation_time"]),

        "saccade_time_s":
            float(attention["saccade_time"]),

        "fov_percent":
            float(foveation["fov_percent"]),

        "foveation_sigma0":
            float(foveation["sigma0"]),

        "foveation_sigma_max":
            float(foveation["sigma_max"]),

        "foveation_scales":
            int(foveation["scales"]),

        "foveation_black_sigma":
            float(foveation["sigmab"]),

        "event_buffer_size":
            int(simulation["ev_buffer"]),

        "event_display_buffer_us":
            int(simulation["evDisplay_buffer"]),

        "event_display_render":
            int(simulation["evDisplay_render"]),

        "simulate_dvs":
            True,

        "simulate_attention":
            True,

        "simulate_foveation":
            True,

        # Foveation outputs and top_down_decisions.jsonl are produced
        # by the simulator independently of these debug visualizations.
        "save_rgb_frames":
            bool(debug),

        "save_events":
            bool(debug),

        "save_attention":
            bool(debug),

        "save_gifs":
            bool(debug),

        "save_initial_fixation":
            bool(debug),

        "show_windows":
            bool(show_windows),
    }


def load_closed_loop_objects(
    split_name: str,
) -> tuple[Path, list[dict], int]:
    split_path = SPLIT_PATHS[split_name]

    split_rows = load_csv(split_path)

    # The closed-loop protocol is only defined on test objects.
    split_rows = [
        {
            **row,
            "object_id":
                normalize_object_id(
                    row["object_id"]
                ),
        }
        for row in split_rows
        if str(
            row.get(
                "split",
                "test",
            )
        ).strip().lower() == "test"
    ]

    init_rows = load_csv(
        INIT_102_PATH
    )

    init_by_object = {
        normalize_object_id(
            row["object_id"]
        ): row
        for row in init_rows
    }

    selected = []
    missing_init = []

    for row in split_rows:
        object_id = row["object_id"]
        init = init_by_object.get(
            object_id
        )

        if init is None:
            missing_init.append(
                object_id
            )
            continue

        selected.append(
            {
                **row,
                "view_id":
                    str(init["view_id"]),

                "x_ref_px":
                    float(
                        init["x_ref_px"]
                    ),

                "y_ref_px":
                    float(
                        init["y_ref_px"]
                    ),
            }
        )

    # mini and small are expected to consist entirely of retained
    # test objects. The full object_split.csv also contains test
    # objects removed by event-density trimming, so the direct-action
    # CSV intentionally reduces it to the retained test set.
    if (
        split_name in {"mini", "small"}
        and missing_init
    ):
        raise RuntimeError(
            f"{split_name!r} contains "
            f"{len(missing_init)} object(s) "
            "without foveation-102 initialization: "
            + ", ".join(
                missing_init[:10]
            )
        )

    selected.sort(
        key=lambda row:
        int(
            row["object_id"].split("_")[1]
        )
    )

    if not selected:
        raise RuntimeError(
            f"No runnable objects found for split {split_name!r}."
        )

    return (
        split_path.resolve(),
        selected,
        len(missing_init),
    )


# ============================================================================
# Main
# ============================================================================

def main(
    argv: list[str] | None = None,
) -> int:
    args = parse_args(argv)

    config = load_json(
        args.params
    )

    if "top_down_controller" not in config:
        raise KeyError(
            "td_test_params.json must contain "
            "a 'top_down_controller' section."
        )

    controller = config["top_down_controller"]

    if str(
        controller.get(
            "attention_mode",
            "",
        )
    ).lower() != "top_down":
        raise ValueError(
            "td_controller_params.json must set "
            "attention_mode='top_down'."
        )

    validate_sequence_length(
        config
    )

    model_seeds = [
        int(seed)
        for seed in controller.get(
            "model_seeds",
            [0, 1, 2],
        )
    ]

    if len(model_seeds) != len(set(model_seeds)):
        raise ValueError(
            "top_down_controller.model_seeds contains duplicates."
        )

    (
        models_dir,
        checkpoint_paths,
        cy_paths,
    ) = resolve_models(
        model_split=args.model_split,
        model_seeds=model_seeds,
        controller=controller,
    )

    (
        split_path,
        objects,
        n_missing_init,
    ) = load_closed_loop_objects(
        args.split
    )

    if args.object_id is not None:
        requested_object = normalize_object_id(
            args.object_id
        )

        objects = [
            row
            for row in objects
            if row["object_id"] == requested_object
        ]

        if not objects:
            raise ValueError(
                f"Object {requested_object} is not available in "
                f"split {args.split!r} with retained foveation-102 initialization."
            )

    if args.max_objects is not None:
        if int(args.max_objects) < 1:
            raise ValueError(
                "--max-objects must be >= 1."
            )

        objects = objects[
            : int(args.max_objects)
        ]

    run_name = (
        f"{args.split}_"
        f"{args.model_split}_"
        f"ensemble_"
        f"simseed{args.sim_seed}"
    )

    if args.object_id is not None:
        run_name += (
            "_"
            + normalize_object_id(
                args.object_id
            )
        )

    output_root = (
        Path(args.output_root)
        .expanduser()
    )

    if not output_root.is_absolute():
        output_root = (
            REPO_ROOT
            / output_root
        )

    output_dir = (
        output_root.resolve()
        / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    common_kwargs = simulation_kwargs(
        config=config,
        controller=controller,
        gpu=args.gpu,
        debug=args.debug,
        show_windows=args.show_windows,
        checkpoint_paths=checkpoint_paths,
        cy_paths=cy_paths,
    )

    n_foveations = int(
        config["Simulation"].get(
            "n_foveations",
            25,
        )
    )

    print()
    print("=" * 88)
    print("CLOSED-LOOP TOP-DOWN TEST")
    print("=" * 88)
    print("Split            :", args.split)
    print("Split CSV        :", split_path)
    print("Objects          :", len(objects))
    if n_missing_init:
        print(
            "Excluded          :",
            n_missing_init,
            "test objects without retained foveation-102 initialization",
        )
    print("Model split      :", args.model_split)
    print("Model seeds      :", model_seeds)
    print("Simulation seed  :", args.sim_seed)
    print("Models dir       :", models_dir)

    for seed, ap_path, cy_path in zip(
        model_seeds,
        checkpoint_paths,
        cy_paths,
    ):
        print(f"AP seed {seed:<2}       :", ap_path)
        print(f"C_y seed {seed:<2}      :", cy_path)
    print(
        "TD candidates    :",
        controller[
            "attention_num_candidates"
        ],
    )
    print("Observed fovs    :", n_foveations)
    print(
        "Total frames     :",
        config[
            "Simulation"
        ][
            "num_frames"
        ],
    )
    print("Output           :", output_dir)
    print("=" * 88)
    print()

    run_config = {
        "split":
            args.split,

        "split_csv":
            str(split_path),

        "model_split":
            args.model_split,

        "model_seeds":
            list(model_seeds),

        "simulation_seed":
            int(args.sim_seed),

        "n_objects":
            len(objects),

        "n_foveations":
            n_foveations,

        "num_frames":
            int(
                config[
                    "Simulation"
                ][
                    "num_frames"
                ]
            ),

        "attention_num_candidates":
            int(
                controller[
                    "attention_num_candidates"
                ]
            ),

        "models_dir":
            str(models_dir),

        "apcltt_checkpoints":
            [
                str(path)
                for path in checkpoint_paths
            ],

        "cy_checkpoints":
            [
                str(path)
                for path in cy_paths
            ],

        "params":
            str(
                Path(
                    args.params
                ).resolve()
            ),
    }

    (
        output_dir
        / "run_config.json"
    ).write_text(
        json.dumps(
            run_config,
            indent=2,
        ),
        encoding="utf-8",
    )

    metadata_rows = []

    for index, row in enumerate(
        objects,
        start=1,
    ):
        object_id = row["object_id"]
        category = str(
            row["object_category"]
        )
        object_no = str(
            row["object_no"]
        )
        view_id = str(
            row["view_id"]
        )

        object_path = None
        status = "ok"
        error = ""

        started_at = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        start_time = (
            time.perf_counter()
        )

        try:
            object_path = (
                resolve_object_path(
                    row
                )
            )

            run_dir = (
                output_dir
                / object_id
                / view_id
            )

            print(
                f"[{index:04d}/{len(objects):04d}] "
                f"{object_id} "
                f"{category}/{object_no}"
            )

            render_camera_motion_sequence(
                object_path=object_path,
                output_dir=run_dir,
                dataset_type="toys",

                # Canonical object view comes from the original
                # foveation-102 initialization metadata.
                object_azimuth_deg=315.0,
                object_elevation_deg=30.0,

                # Start from original FOVEA-4K TEST foveation #102.
                initial_fixation_mode="test",
                initial_fixation_xy_px=(
                    float(
                        row[
                            "x_ref_px"
                        ]
                    ),
                    float(
                        row[
                            "y_ref_px"
                        ]
                    ),
                ),

                clean_output=True,
                seed=int(
                    args.sim_seed
                ),

                **common_kwargs,
            )

        except Exception as exc:
            status = "failed"
            error = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            print(
                f"    FAILED: {error}"
            )

        runtime_s = (
            time.perf_counter()
            - start_time
        )

        metadata_rows.append(
            {
                "run_name":
                    run_name,

                "split":
                    args.split,

                "model_split":
                    args.model_split,

                "model_seeds":
                    ",".join(
                        str(seed)
                        for seed in model_seeds
                    ),

                "simulation_seed":
                    int(args.sim_seed),

                "status":
                    status,

                "object_id":
                    object_id,

                "object_category":
                    category,

                "object_no":
                    object_no,

                "view_id":
                    view_id,

                "x_ref_px":
                    float(
                        row[
                            "x_ref_px"
                        ]
                    ),

                "y_ref_px":
                    float(
                        row[
                            "y_ref_px"
                        ]
                    ),

                "object_path":
                    (
                        str(object_path)
                        if object_path
                        is not None
                        else ""
                    ),

                "runtime_s":
                    f"{runtime_s:.4f}",

                "started_at_utc":
                    started_at,

                "error":
                    error,
            }
        )

    metadata_path = (
        output_dir
        / "metadata.csv"
    )

    with metadata_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                metadata_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            metadata_rows
        )

    ok = sum(
        row["status"] == "ok"
        for row in metadata_rows
    )

    failed = (
        len(metadata_rows)
        - ok
    )

    print()
    print("=" * 88)
    print("CLOSED-LOOP TEST COMPLETE")
    print("=" * 88)
    print("Run       :", run_name)
    print("Objects   :", len(metadata_rows))
    print("OK        :", ok)
    print("Failed    :", failed)
    print("Metadata  :", metadata_path)
    print("Output    :", output_dir)
    print("=" * 88)

    return (
        0
        if failed == 0
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
