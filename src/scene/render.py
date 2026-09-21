"""
Alejandro Rodriguez-Garcia 01/08/2026
    Online pipeline API:
        fixation -> DVS -> attention/foveation -> physical saccade -> fixation
        
"""
from __future__ import annotations


def resolve_initial_fixation_xy(
    object_mask,
    mode="center",
    manual_xy_px=None,
    rng=None,
):
    """Resolve the initial camera fixation in the centred reference view.

    Supported modes
    ---------------
    center
        Original FOVEA-4K initial camera orientation. No pre-rotation.

    manual
        Use ``manual_xy_px=(x, y)`` as a reference-plane direction. The
        coordinate may lie outside the initial object mask or outside the
        initial image; it is still a valid pinhole-camera direction.

    random
        Sample one reference pixel uniformly from the initial object mask.
        This is an initialization utility only; it does not alter the later
        FOVEA-4K attention/saccade dynamics.

    test
        Same geometric operation as ``manual`` but named explicitly for the
        closed-loop protocol: pass the reconstructed FOVEA-4K foveation-102
        ``(x_ref_px, y_ref_px)``. Out-of-frame values are allowed.
    """
    import numpy as np

    mask = np.asarray(object_mask).astype(bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("object_mask must be a non-empty 2D binary mask.")

    height, width = mask.shape
    centre_x = 0.5 * (width - 1)
    centre_y = 0.5 * (height - 1)

    mode = str(mode).lower()
    valid_modes = {"center", "manual", "random", "test"}
    if mode not in valid_modes:
        raise ValueError(
            "initial_fixation_mode must be 'center', 'manual', 'random', "
            f"or 'test'; got {mode!r}."
        )

    if mode == "center":
        x = int(round(centre_x))
        y = int(round(centre_y))
        return (float(centre_x), float(centre_y)), {
            "inside_sensor": True,
            "inside_object_mask": bool(mask[y, x]),
            "candidate_count": 1,
        }

    if mode in {"manual", "test"}:
        if manual_xy_px is None or len(manual_xy_px) != 2:
            raise ValueError(
                "initial_fixation_xy_px=(x, y) is required when "
                f"initial_fixation_mode={mode!r}."
            )

        x = float(manual_xy_px[0])
        y = float(manual_xy_px[1])
        if not np.isfinite([x, y]).all():
            raise ValueError("initial_fixation_xy_px must contain finite values.")

        inside_sensor = (0.0 <= x < width) and (0.0 <= y < height)
        inside_object_mask = False
        if inside_sensor:
            xi = int(np.clip(round(x), 0, width - 1))
            yi = int(np.clip(round(y), 0, height - 1))
            inside_object_mask = bool(mask[yi, xi])

        return (x, y), {
            "inside_sensor": bool(inside_sensor),
            "inside_object_mask": bool(inside_object_mask),
            "candidate_count": 1,
        }

    # mode == "random": uniform sample over the complete initial object mask.
    candidate_yx = np.argwhere(mask)
    if len(candidate_yx) == 0:
        raise ValueError("The object mask contains no valid fixation pixels.")
    if rng is None:
        rng = np.random.default_rng()

    selected_index = int(rng.integers(0, len(candidate_yx)))
    y, x = candidate_yx[selected_index]
    mask_ys, mask_xs = np.nonzero(mask)

    return (float(x), float(y)), {
        "inside_sensor": True,
        "inside_object_mask": True,
        "candidate_count": int(len(candidate_yx)),
        "object_bbox_xyxy": [
            int(mask_xs.min()),
            int(mask_ys.min()),
            int(mask_xs.max()),
            int(mask_ys.max()),
        ],
    }

def _prepare_scene(
    object_path,
    dataset_type,
    resolution,
    samples,
    use_gpu,
    gpu_index,
    object_target_size,
    object_azimuth_deg,
    object_elevation_deg,
    camera_position,
    camera_target,
    focal_length,
    sensor_width_mm,
    light_location,
    light_size,
    light_strength,
    light_temperature,
    seed,
):
    """Create the Blender scene, object, light and camera."""
    import bpy
    import numpy as np
    from mathutils import Vector

    from scene import blender_scene

    blender_scene.clear_scene()
    scene = bpy.context.scene

    blender_scene.configure_simple_render(
        scene,
        resolution=int(resolution),
        samples=int(samples),
        use_gpu=bool(use_gpu),
        gpu_index=int(gpu_index),
    )

    scene.cycles.seed = int(seed)
    scene.cycles.use_animated_seed = False

    obj = blender_scene.load_obj(scene, str(object_path), str(dataset_type))

    bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bpy.ops.object.editmode_toggle()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.editmode_toggle()

    vertices = np.array([vertex.co for vertex in obj.data.vertices])
    max_abs_vertex = float(np.max(np.abs(vertices)))
    if max_abs_vertex <= 0:
        raise ValueError("The loaded object has an invalid zero spatial extent.")

    obj.scale = (
        obj.scale
        * float(object_target_size)
        / max_abs_vertex
    )

    bpy.ops.object.transform_apply(
        scale=True,
        location=True,
        rotation=True,
    )

    obj.location = Vector((0.0, 0.0, 0.0))
    blender_scene.apply_rot(obj, "Y", float(object_azimuth_deg))
    blender_scene.apply_rot(obj, "X", float(object_elevation_deg))

    bpy.ops.object.transform_apply(
        scale=False,
        location=False,
        rotation=True,
    )

    blender_scene.make_area_lamp(
        tuple(light_location),
        (0.0, 0.0, 0.0),
        size_x=float(light_size),
        size_y=float(light_size),
        strength=float(light_strength),
        temp=float(light_temperature),
    )

    # Square sensor, as in the current ActiveVisSim configuration.
    sensor_height_mm = float(sensor_width_mm)

    camera = blender_scene.create_camera(
        location=tuple(camera_position),
        target=tuple(camera_target),
        focal_length=float(focal_length),
        sensor_width_mm=float(sensor_width_mm),
        sensor_height_mm=sensor_height_mm,
        name="Sensor",
    )

    scene.camera = camera
    return scene, obj, camera


def render_still(
    object_path,
    output_path,
    dataset_type="toys",
    resolution=128,
    samples=256,
    use_gpu=True,
    gpu_index=0,
    object_target_size=0.45,
    object_azimuth_deg=315.0,
    object_elevation_deg=30.0,
    camera_position=(0.0, 0.0, 1.5),
    camera_target=(0.0, 0.0, 0.0),
    focal_length=50.0,
    sensor_width_mm=32.0,
    light_location=(0.0, 0.0, 5.0),
    light_size=10.0,
    light_strength=30.0,
    light_temperature=6000.0,
    initial_fixation_mode="center",
    initial_fixation_xy_px=None,
    seed=0,
):
    """Render one RGB frame from a configurable initial retinal fixation.

    ``camera_position`` and ``camera_target`` define the common centred 3D
    reference view. ``initial_fixation_mode`` then selects the retinal point
    that should become the optical centre of the returned image:

    ``center``
        Preserve the original centred camera orientation.

    ``manual``
        Use ``initial_fixation_xy_px=(x, y)`` in the reference plane. The
        coordinate may lie outside the initial mask or image.

    ``test``
        Same as manual, intended for a reconstructed FOVEA-4K foveation-102
        reference-plane coordinate.

    ``random``
        Sample one reference pixel uniformly from the object mask. The same
        seed derivation used by :func:`render_camera_motion_sequence` is used,
        so a still and a sequence with matching scene parameters, resolution,
        and ``seed`` select the same random initial fixation.

    In addition to the final fixated image, the function writes a centred
    reference image, its object mask, and a marked preview of the selected
    point. Their paths are returned in the result dictionary.
    """
    from pathlib import Path

    import bpy
    import cv2
    import numpy as np

    from scene import blender_scene
    from scene.camera_motion import ActiveVisCameraMotion

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = output_path.suffix if output_path.suffix else ".png"
    reference_rgb_path = output_path.with_name(
        f"{output_path.stem}_reference_centered{suffix}"
    )
    reference_mask_path = output_path.with_name(
        f"{output_path.stem}_reference_mask.png"
    )
    reference_marked_path = output_path.with_name(
        f"{output_path.stem}_reference_fixation.png"
    )

    scene, obj, camera = _prepare_scene(
        object_path=object_path,
        dataset_type=dataset_type,
        resolution=resolution,
        samples=samples,
        use_gpu=use_gpu,
        gpu_index=gpu_index,
        object_target_size=object_target_size,
        object_azimuth_deg=object_azimuth_deg,
        object_elevation_deg=object_elevation_deg,
        camera_position=camera_position,
        camera_target=camera_target,
        focal_length=focal_length,
        sensor_width_mm=sensor_width_mm,
        light_location=light_location,
        light_size=light_size,
        light_strength=light_strength,
        light_temperature=light_temperature,
        seed=seed,
    )

    # Render the common centred reference view.
    scene.render.filepath = str(reference_rgb_path)
    bpy.ops.render.render(write_still=True)
    reference_bgr = cv2.imread(str(reference_rgb_path), cv2.IMREAD_COLOR)
    if reference_bgr is None:
        raise RuntimeError(
            f"Could not read initial reference render: {reference_rgb_path}"
        )

    # Build the object mask automatically from the same view.
    reference_mask = blender_scene.render_object_mask_current_view(
        scene,
        reference_mask_path,
    )
    reference_mask = np.asarray(reference_mask).astype(bool)
    cv2.imwrite(
        str(reference_mask_path),
        reference_mask.astype(np.uint8) * 255,
    )

    # Initialization utility only. The original simulator has no random
    # initial-fixation mode, so this RNG is intentionally isolated from the
    # later FOVEA-4K dynamics.
    initial_fixation_rng = np.random.default_rng(int(seed))

    initial_fixation_xy, initial_selection_info = resolve_initial_fixation_xy(
        reference_mask,
        mode=initial_fixation_mode,
        manual_xy_px=initial_fixation_xy_px,
        rng=initial_fixation_rng,
    )
    initial_x, initial_y = initial_fixation_xy

    # Save a visible preview of the selected point in the centred view.
    reference_marked = reference_bgr.copy()
    marker_radius = max(3, int(round(int(resolution) * 0.025)))
    marker_size = max(7, int(round(int(resolution) * 0.06)))
    cv2.circle(
        reference_marked,
        (int(initial_x), int(initial_y)),
        marker_radius,
        (0, 0, 255),
        2,
    )
    cv2.drawMarker(
        reference_marked,
        (int(initial_x), int(initial_y)),
        (0, 255, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=marker_size,
        thickness=1,
    )
    cv2.imwrite(str(reference_marked_path), reference_marked)

    # Convert the selected reference pixel into a camera rotation. No drift,
    # microsaccade, or temporal update occurs in a still render.
    motion = ActiveVisCameraMotion(
        camera,
        drift_sigma_deg=(0.0, 0.0),
        microsaccade_rate_hz=0.0,
        seed=int(seed),
    )

    if str(initial_fixation_mode).lower() == "center":
        initial_motion_info = {
            "target_x_px": float(0.5 * (int(resolution) - 1)),
            "target_y_px": float(0.5 * (int(resolution) - 1)),
            "applied_pan_rad": 0.0,
            "applied_tilt_rad": 0.0,
            "applied_pan_deg": 0.0,
            "applied_tilt_deg": 0.0,
        }
    else:
        initial_motion_info = motion.set_initial_fixation_to_pixel(
            target_x=initial_x,
            target_y=initial_y,
            width=int(resolution),
            height=int(resolution),
        )

    # Render the actual view used at fixation zero.
    scene.render.filepath = str(output_path)
    bpy.ops.render.render(write_still=True)

    initial_fixation_info = {
        "mode": str(initial_fixation_mode).lower(),
        "seed": int(seed),
        "reference_target_xy_px": [float(initial_x), float(initial_y)],
        "retinal_centre_xy_px": [
            float(0.5 * (int(resolution) - 1)),
            float(0.5 * (int(resolution) - 1)),
        ],
        **initial_selection_info,
        **initial_motion_info,
    }

    return {
        "image_path": str(output_path),
        "object_name": obj.name,
        "camera_name": camera.name,
        "initial_fixation": initial_fixation_info,
        "reference_centered_view": str(reference_rgb_path),
        "reference_object_mask": str(reference_mask_path),
        "reference_selected_fixation": str(reference_marked_path),
        "initial_fixated_view": str(output_path),
    }


def render_camera_motion_sequence(
    object_path,
    output_dir,
    dataset_type="toys",
    num_frames=100,
    fps=1000,
    resolution=128,
    samples=256,
    use_gpu=True,
    gpu_index=0,
    object_target_size=0.45,
    object_azimuth_deg=315.0,
    object_elevation_deg=30.0,
    camera_position=(0.0, 0.0, 1.5),
    camera_target=(0.0, 0.0, 0.0),
    focal_length=50.0,
    sensor_width_mm=32.0,
    light_location=(0.0, 0.0, 5.0),
    light_size=10.0,
    light_strength=30.0,
    light_temperature=6000.0,
    drift_sigma_deg=(0.01, 0.009),
    microsaccade_rate_hz=10.0,
    microsaccade_amp_deg=(0.2, 1.0),
    microsaccade_dur_ms=(10, 30),
    drift_freeze_during_ms=True,
    dvs_th_pos=0.15,
    dvs_th_neg=0.15,
    dvs_th_noise=0.05,
    dvs_latency_us=500,
    dvs_tau_us=300,
    dvs_jitter_us=100,
    dvs_background_rate_on=0.0001,
    dvs_background_rate_off=0.0001,
    dvs_refractory_us=40,
    dvs_noise_pos_path=None,
    dvs_noise_neg_path=None,
    attention_size_krn=10,
    attention_r0=2.0,
    attention_rho=0.05,
    attention_theta_pi=1.5,
    attention_n_thetas=8,
    attention_thick=3.0,
    attention_filter_resize=(1.0, 1.0),
    attention_offset=(0.0, 0.0),
    attention_num_pyr=3,
    attention_tau_mem=0.3,
    attention_stride=1,
    attention_out_ch=1,
    attention_beta=0.0005,
    attention_mode="bottom_up",
    attention_num_candidates=10,
    apcltt_checkpoint=None,
    cy_checkpoint=None,
    apcltt_checkpoints=None,
    cy_checkpoints=None,
    apcltt_device=None,
    initial_fixation_mode="center",
    initial_fixation_xy_px=None,
    shared_initial_rgb_dir=None,
    shared_initial_mask_dir=None,
    fixation_time_s=0.1,
    saccade_time_s=0.05,
    fov_percent=0.1,
    foveation_sigma0=1e-8,
    foveation_sigma_max=50.0,
    foveation_scales=6,
    foveation_black_sigma=20.0,
    event_buffer_size=0,
    event_display_buffer_us=10000,
    event_display_render=0,
    rgb_gif_fps=50.0,
    events_gif_fps=50.0,
    attention_gif_fps=1.0,
    foveation_gif_fps=1.0,
    simulate_dvs=True,
    simulate_attention=True,
    simulate_foveation=True,
    save_rgb_frames=True,
    save_events=True,
    save_attention=True,
    save_gifs=True,
    save_initial_fixation=True,
    show_windows=False,
    clean_output=True,
    seed=0,
):
    """Run the online active-vision simulation frame by frame.

    Every fixation accumulates DVS events for ``fixation_time_s`` seconds.
    Before the first fixation, ``initial_fixation_mode`` may instantaneously
    rotate the camera so that a manually chosen or randomly mask-sampled
    point from the original centred view becomes the retinal centre. ``camera_position`` and
    ``camera_target`` still define the common 3D reference view.

    Attention and foveations are then computed around the current retinal
    centre, and the selected target launches a physical camera saccade lasting
    ``saccade_time_s`` seconds. Events generated during the physical saccade
    continue updating the DVS state, but are not accumulated for the next
    attention decision or its foveations, matching ActiveVisSim. When
    ``save_events=True``, the complete DVS stream is also retained in
    ``EVENTS/events.dat``.

    ``shared_initial_rgb_dir`` is an optional diagnostic/control hook. When
    provided, frames from the complete first fixation (frame 0 through the
    first attention-decision frame, inclusive) are read from that directory
    instead of being rendered again. This allows BU and TD control runs to
    receive exactly the same RGB input despite tiny non-bitwise-deterministic
    differences between independent Cycles GPU renders. Normal dataset
    generation leaves this as ``None`` and is therefore unchanged.

    ``shared_initial_mask_dir`` is the analogous optional hook for the object
    mask used at the first attention decision. It is intended to be supplied
    together with ``shared_initial_rgb_dir`` in controlled BU-vs-TD checks.

    This backend intentionally exposes no open-loop/closed-loop switch.
    """
    from pathlib import Path
    import csv
    import json
    import random
    import shutil

    import bpy
    import cv2
    import numpy as np
    import torch

    from IEBCS.dvs_sensor import DvsSensor
    from IEBCS.event_buffer import EventBuffer
    from IEBCS.event_display import EventDisplay
    from attention.attention import (
        initialise_attention,
        make_attention_debug_panel,
        make_hierarchical_attention_debug_panel,
        run_attention,
        run_hierarchical_attention,
    )
    from attention.apcltt import (
        APCLTTEnsembleTopDownScorer,
        APCLTTTopDownScorer,
    )
    from attention.foveation import (
        event_crop_buffer,
        event_fov_buffer,
        foveate_black,
        foveate_blur,
        foveate_crop,
    )
    from scene import blender_scene
    from scene.camera_motion import ActiveVisCameraMotion

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    if not simulate_dvs:
        raise ValueError(
            "The online active-vision simulation requires "
            "simulate_dvs=True."
        )

    if not simulate_attention:
        raise ValueError(
            "The online active-vision simulation requires "
            "simulate_attention=True."
        )

    if simulate_foveation and not simulate_attention:
        raise ValueError(
            "simulate_foveation=True requires simulate_attention=True."
        )

    attention_mode = str(attention_mode).lower()
    if attention_mode not in {"bottom_up", "top_down"}:
        raise ValueError("attention_mode must be 'bottom_up' or 'top_down'")

    # Backward-compatible single-model mode uses ``apcltt_checkpoint`` and
    # ``cy_checkpoint``. The revised controller uses the plural arguments and
    # loads all model/decoder seeds simultaneously. Do not silently mix the
    # two APIs because that would make the controller identity ambiguous.
    use_apcltt_ensemble = False
    apcltt_checkpoint_list = None
    cy_checkpoint_list = None

    if attention_mode == "top_down":
        ensemble_requested = (
            apcltt_checkpoints is not None
            or cy_checkpoints is not None
        )

        if ensemble_requested:
            if apcltt_checkpoint is not None or cy_checkpoint is not None:
                raise ValueError(
                    "Use either singular AP/C_y checkpoint arguments or "
                    "plural ensemble checkpoint arguments, not both."
                )
            if apcltt_checkpoints is None or cy_checkpoints is None:
                raise ValueError(
                    "Ensemble top-down attention requires both "
                    "apcltt_checkpoints and cy_checkpoints."
                )

            apcltt_checkpoint_list = list(apcltt_checkpoints)
            cy_checkpoint_list = list(cy_checkpoints)

            if len(apcltt_checkpoint_list) < 1:
                raise ValueError(
                    "apcltt_checkpoints must contain at least one model"
                )
            if len(apcltt_checkpoint_list) != len(cy_checkpoint_list):
                raise ValueError(
                    "apcltt_checkpoints and cy_checkpoints must have the "
                    "same length"
                )

            use_apcltt_ensemble = True

        else:
            if apcltt_checkpoint is None:
                raise ValueError(
                    "attention_mode='top_down' requires apcltt_checkpoint "
                    "or apcltt_checkpoints"
                )
            if cy_checkpoint is None:
                raise ValueError(
                    "attention_mode='top_down' requires cy_checkpoint "
                    "or cy_checkpoints"
                )

        if not simulate_foveation:
            raise ValueError(
                "Top-down AP-CLTT requires simulate_foveation=True because "
                "the bundled model was trained on event foveations."
            )
        if int(attention_num_candidates) < 1:
            raise ValueError("attention_num_candidates must be at least 1")

    num_frames = int(num_frames)
    fps = int(fps)
    resolution = int(resolution)

    if num_frames <= 0:
        raise ValueError("num_frames must be greater than zero.")
    if fps <= 0:
        raise ValueError("fps must be greater than zero.")
    if resolution <= 0:
        raise ValueError("resolution must be greater than zero.")
    if float(fixation_time_s) <= 0:
        raise ValueError("fixation_time_s must be greater than zero.")
    if float(saccade_time_s) <= 0:
        raise ValueError("saccade_time_s must be greater than zero.")
    if not 0 < float(fov_percent) <= 1:
        raise ValueError("fov_percent must lie in the interval (0, 1].")

    gif_fps_values = {
        "rgb_gif_fps": rgb_gif_fps,
        "events_gif_fps": events_gif_fps,
        "attention_gif_fps": attention_gif_fps,
        "foveation_gif_fps": foveation_gif_fps,
    }
    for name, value in gif_fps_values.items():
        if float(value) <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    # ------------------------------------------------------------------
    # Master simulation seed
    # ------------------------------------------------------------------
    # ``seed`` is the single reproducibility control for the complete online
    # simulation. Components that own independent RNG streams receive this
    # seed explicitly below; the global RNGs are also seeded as a safety net
    # for legacy code paths that may still use module-level random functions.
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Optional shared first-fixation inputs (diagnostic/control only)
    # ------------------------------------------------------------------
    shared_initial_rgb_dir = (
        None
        if shared_initial_rgb_dir is None
        else Path(shared_initial_rgb_dir).expanduser().resolve()
    )
    shared_initial_mask_dir = (
        None
        if shared_initial_mask_dir is None
        else Path(shared_initial_mask_dir).expanduser().resolve()
    )

    if shared_initial_rgb_dir is not None and not shared_initial_rgb_dir.is_dir():
        raise FileNotFoundError(
            "shared_initial_rgb_dir does not exist or is not a directory: "
            f"{shared_initial_rgb_dir}"
        )

    if shared_initial_mask_dir is not None and not shared_initial_mask_dir.is_dir():
        raise FileNotFoundError(
            "shared_initial_mask_dir does not exist or is not a directory: "
            f"{shared_initial_mask_dir}"
        )

    if shared_initial_mask_dir is not None and shared_initial_rgb_dir is None:
        raise ValueError(
            "shared_initial_mask_dir is only meaningful together with "
            "shared_initial_rgb_dir."
        )

    # ------------------------------------------------------------------
    # Output folders
    # ------------------------------------------------------------------
    output_dir = Path(output_dir)

    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    dirs = {
        # Dataset outputs
        "rgb_crop": output_dir / "RGB" / "crops",
        "rgb_black": output_dir / "RGB" / "fov_black",
        "rgb_blur": output_dir / "RGB" / "fov_blur",
        "lum_crop": output_dir / "LUM" / "crops",
        "lum_black": output_dir / "LUM" / "fov_black",
        "lum_blur": output_dir / "LUM" / "fov_blur",
        "event_crop": output_dir / "EVENTS" / "crops",
        "event_fov": output_dir / "EVENTS" / "fov_events",

        # Optional initial-fixation report
        "initial": output_dir / "initial_fixation",

        # Visualization / inspection
        "frames": output_dir / "visualization" / "frames",
        "masks": output_dir / "visualization" / "masks",
        "event_vis": output_dir / "visualization" / "events",
        "attention": output_dir / "visualization" / "attention",
        "gifs": output_dir / "visualization" / "gifs",

        # Temporary runtime files
        "tmp": output_dir / "tmp",
    }

    required_dirs = [
        dirs["rgb_crop"],
        dirs["rgb_black"],
        dirs["rgb_blur"],
        dirs["lum_crop"],
        dirs["lum_black"],
        dirs["lum_blur"],
        dirs["event_crop"],
        dirs["event_fov"],
        dirs["masks"],
        dirs["tmp"],
    ]

    if save_rgb_frames:
        required_dirs.append(dirs["frames"])
    if save_events:
        required_dirs.append(dirs["event_vis"])
    if save_attention:
        required_dirs.append(dirs["attention"])
    if save_gifs:
        required_dirs.append(dirs["gifs"])
    if save_initial_fixation:
        required_dirs.append(dirs["initial"])

    for directory in required_dirs:
        directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Component RNGs
    # ------------------------------------------------------------------
    # Initial-fixation sampling and probabilistic event foveation use their
    # own NumPy generators. They are deterministic functions of the master
    # simulation seed and therefore reproduce exactly across BU/TD runs.
    initial_fixation_rng = np.random.default_rng(seed)
    foveation_rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Scene and camera motion
    # ------------------------------------------------------------------
    scene, obj, camera = _prepare_scene(
        object_path=object_path,
        dataset_type=dataset_type,
        resolution=resolution,
        samples=samples,
        use_gpu=use_gpu,
        gpu_index=gpu_index,
        object_target_size=object_target_size,
        object_azimuth_deg=object_azimuth_deg,
        object_elevation_deg=object_elevation_deg,
        camera_position=camera_position,
        camera_target=camera_target,
        focal_length=focal_length,
        sensor_width_mm=sensor_width_mm,
        light_location=light_location,
        light_size=light_size,
        light_strength=light_strength,
        light_temperature=light_temperature,
        seed=seed,
    )

    motion = ActiveVisCameraMotion(
        camera=camera,
        drift_sigma_deg=drift_sigma_deg,
        microsaccade_rate_hz=microsaccade_rate_hz,
        microsaccade_amp_deg=microsaccade_amp_deg,
        microsaccade_dur_ms=microsaccade_dur_ms,
        drift_freeze_during_ms=drift_freeze_during_ms,
        seed=int(seed),
    )

    # ------------------------------------------------------------------
    # Initial retinal fixation
    # ------------------------------------------------------------------
    initial_work_dir = (
        dirs["initial"]
        if save_initial_fixation
        else dirs["tmp"]
    )

    reference_rgb_path = initial_work_dir / "reference_centered_view.png"
    reference_mask_path = initial_work_dir / "reference_object_mask.png"
    reference_marked_path = initial_work_dir / "reference_selected_fixation.png"
    fixated_rgb_path = initial_work_dir / "initial_fixated_view.png"
    fixated_mask_path = initial_work_dir / "initial_fixated_mask.png"

    scene.render.filepath = str(reference_rgb_path)
    bpy.ops.render.render(write_still=True)
    reference_bgr = cv2.imread(str(reference_rgb_path), cv2.IMREAD_COLOR)
    if reference_bgr is None:
        raise RuntimeError(
            f"Could not read initial reference render: {reference_rgb_path}"
        )

    reference_mask = blender_scene.render_object_mask_current_view(
        scene,
        reference_mask_path,
    )
    cv2.imwrite(
        str(reference_mask_path),
        reference_mask.astype(np.uint8) * 255,
    )

    initial_fixation_xy, initial_selection_info = resolve_initial_fixation_xy(
        reference_mask,
        mode=initial_fixation_mode,
        manual_xy_px=initial_fixation_xy_px,
        rng=initial_fixation_rng,
    )
    initial_x, initial_y = initial_fixation_xy

    reference_marked = reference_bgr.copy()
    cv2.circle(
        reference_marked,
        (int(initial_x), int(initial_y)),
        max(3, int(round(resolution * 0.025))),
        (0, 0, 255),
        2,
    )
    cv2.drawMarker(
        reference_marked,
        (int(initial_x), int(initial_y)),
        (0, 255, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=max(7, int(round(resolution * 0.06))),
        thickness=1,
    )
    cv2.imwrite(str(reference_marked_path), reference_marked)

    if str(initial_fixation_mode).lower() == "center":
        # Preserve the historical centred camera exactly; rounding a
        # half-pixel centre to an integer must not introduce a tiny rotation.
        initial_motion_info = {
            "target_x_px": float(0.5 * (resolution - 1)),
            "target_y_px": float(0.5 * (resolution - 1)),
            "applied_pan_rad": 0.0,
            "applied_tilt_rad": 0.0,
            "applied_pan_deg": 0.0,
            "applied_tilt_deg": 0.0,
        }
    else:
        initial_motion_info = motion.set_initial_fixation_to_pixel(
            target_x=initial_x,
            target_y=initial_y,
            width=resolution,
            height=resolution,
        )

    scene.render.filepath = str(fixated_rgb_path)
    bpy.ops.render.render(write_still=True)
    fixated_mask = blender_scene.render_object_mask_current_view(
        scene,
        fixated_mask_path,
    )
    cv2.imwrite(
        str(fixated_mask_path),
        fixated_mask.astype(np.uint8) * 255,
    )

    initial_fixation_info = {
        "mode": str(initial_fixation_mode).lower(),
        "seed": int(seed),
        "reference_target_xy_px": [float(initial_x), float(initial_y)],
        "retinal_centre_xy_px": [
            float(0.5 * (resolution - 1)),
            float(0.5 * (resolution - 1)),
        ],
        **initial_selection_info,
        **initial_motion_info,
        "reference_centered_view": (
            str(reference_rgb_path) if save_initial_fixation else None
        ),
        "reference_object_mask": (
            str(reference_mask_path) if save_initial_fixation else None
        ),
        "reference_selected_fixation": (
            str(reference_marked_path) if save_initial_fixation else None
        ),
        "initial_fixated_view": (
            str(fixated_rgb_path) if save_initial_fixation else None
        ),
        "initial_fixated_mask": (
            str(fixated_mask_path) if save_initial_fixation else None
        ),
    }

    initial_fixation_json_path = None
    if save_initial_fixation:
        initial_fixation_json_path = (
            dirs["initial"] / "initial_fixation.json"
        )
        initial_fixation_json_path.write_text(
            json.dumps(initial_fixation_info, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # DVS
    # ------------------------------------------------------------------
    dvs = DvsSensor(
        "Sensor",
        seed=seed,
    )
    dvs.set_shape(resolution, resolution)
    dvs.set_dvs_sensor(
        th_pos=float(dvs_th_pos),
        th_neg=float(dvs_th_neg),
        th_n=float(dvs_th_noise),
        lat=float(dvs_latency_us),
        tau=float(dvs_tau_us),
        jit=float(dvs_jitter_us),
        bgnp=float(dvs_background_rate_on),
        bgnn=float(dvs_background_rate_off),
        ref=float(dvs_refractory_us),
    )

    # The original FOVEA-4K online script reinitialises comparator thresholds
    # once after set_dvs_sensor(). Preserve that behaviour exactly.
    dvs.init_thresholds()

    if dvs_noise_pos_path and dvs_noise_neg_path:
        dvs.init_bgn_hist(
            str(dvs_noise_pos_path),
            str(dvs_noise_neg_path),
        )

    # ------------------------------------------------------------------
    # Attention
    # ------------------------------------------------------------------
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Keep the original BU draw on an RNG stream that is independent of the
    # additional K-1 top-down candidate draws. This guarantees that TD
    # proposal generation cannot advance the future sequence of original BU
    # samples merely because it draws extra candidates.
    attention_generator = torch.Generator(device=device)
    attention_generator.manual_seed(seed)

    attention_candidate_generator = torch.Generator(device=device)
    attention_candidate_generator.manual_seed(seed + 1)

    attention_params = {
        "size_krn": int(attention_size_krn),
        "r0": float(attention_r0),
        "rho": float(attention_rho),
        "theta": float(attention_theta_pi) * np.pi,
        "thetas": np.linspace(
            0.0,
            2.0 * np.pi,
            int(attention_n_thetas),
            dtype=np.float32,
        ),
        "n_thetas": int(attention_n_thetas),
        "thick": float(attention_thick),
        "fltr_resize_perc": list(attention_filter_resize),
        "offset": list(attention_offset),
        "num_pyr": int(attention_num_pyr),
        "tau_mem": float(attention_tau_mem),
        "stride": int(attention_stride),
        "out_ch": int(attention_out_ch),
        "beta": float(attention_beta),
    }

    net_attention = initialise_attention(
        device,
        attention_params,
    )

    apcltt_scorer = None
    if attention_mode == "top_down":
        scorer_device = apcltt_device if apcltt_device is not None else device

        if use_apcltt_ensemble:
            apcltt_scorer = APCLTTEnsembleTopDownScorer.from_checkpoints(
                checkpoint_paths=apcltt_checkpoint_list,
                cy_checkpoint_paths=cy_checkpoint_list,
                device=scorer_device,
            )
        else:
            apcltt_scorer = APCLTTTopDownScorer.from_checkpoint(
                apcltt_checkpoint,
                cy_checkpoint_path=cy_checkpoint,
                device=scorer_device,
            )

    attention_window = torch.zeros(
        (1, resolution, resolution),
        dtype=torch.float32,
        device=device,
    )

    # ------------------------------------------------------------------
    # Time and buffers
    # ------------------------------------------------------------------
    dt_s = 1.0 / float(fps)
    dt_us = int(round(dt_s * 1e6))
    fixation_us = int(round(float(fixation_time_s) * 1e6))

    # Frame 0 initialises the DVS reference image. The first fixation then
    # accumulates ``fixation_us`` over subsequent frames. Therefore the first
    # attention decision occurs at this inclusive frame index.
    shared_initial_last_frame = int(
        np.ceil(float(fixation_us) / float(dt_us))
    )

    if shared_initial_rgb_dir is not None:
        missing_shared_frames = [
            shared_initial_rgb_dir / f"frame_{i:05d}.png"
            for i in range(shared_initial_last_frame + 1)
            if not (shared_initial_rgb_dir / f"frame_{i:05d}.png").is_file()
        ]
        if missing_shared_frames:
            preview = "\n".join(str(path) for path in missing_shared_frames[:10])
            raise FileNotFoundError(
                "shared_initial_rgb_dir is missing first-fixation frame(s). "
                f"Expected frame_00000.png through "
                f"frame_{shared_initial_last_frame:05d}.png. "
                f"First missing path(s):\n{preview}"
            )

    if shared_initial_mask_dir is not None:
        first_mask_path = (
            shared_initial_mask_dir
            / f"mask_{shared_initial_last_frame:05d}.png"
        )
        if not first_mask_path.is_file():
            raise FileNotFoundError(
                "shared_initial_mask_dir does not contain the first-decision "
                f"mask: {first_mask_path}"
            )

    scene.frame_start = 0
    scene.frame_end = num_frames - 1
    scene.render.fps = fps

    global_events = (
        EventBuffer(int(event_buffer_size))
        if save_events
        else None
    )

    event_crop = (
        EventBuffer(int(event_buffer_size))
        if simulate_foveation
        else None
    )
    event_foveated = (
        EventBuffer(int(event_buffer_size))
        if simulate_foveation
        else None
    )

    event_display = (
        EventDisplay(
            "Events",
            resolution,
            resolution,
            int(event_display_buffer_us),
            render=int(event_display_render),
            display_time=True,
            show_window=bool(show_windows),
        )
        if (save_events or show_windows)
        else None
    )

    dvs_initialized = False
    fixation_elapsed_us = 0
    state = "STATE_FIXATE"
    event_png_idx = 0

    trajectory = np.zeros(
        (num_frames, 3),
        dtype=np.float64,
    )
    saccades_dxdy = []
    saccades_dang = []
    top_down_decisions = []
    metadata = [] if save_rgb_frames else None

    # ------------------------------------------------------------------
    # Online frame-by-frame simulation
    # ------------------------------------------------------------------
    for frame_index in range(num_frames):
        # Updates drift, microsaccades and any active attention saccade.
        motion_info = motion.update_time(dt_s)
        timestamp_us = frame_index * dt_us

        # Original FOVEA-4K debug trajectory stores eye-controller angles.
        trajectory[frame_index] = [
            timestamp_us,
            float(motion_info["pan_rad"]),
            float(motion_info["tilt_rad"]),
        ]

        # Optional metadata only; does not enter the simulation dynamics.
        target_world = obj.matrix_world.translation
        object_x, object_y = blender_scene.world_to_pixel(
            scene,
            camera,
            target_world,
            resolution,
            resolution,
        )

        frame_path = (
            dirs["frames"]
            / f"frame_{frame_index:05d}.png"
        )
        render_path = (
            frame_path
            if save_rgb_frames
            else dirs["tmp"] / "current.png"
        )

        use_shared_initial_rgb = (
            shared_initial_rgb_dir is not None
            and frame_index <= shared_initial_last_frame
        )

        if use_shared_initial_rgb:
            shared_frame_path = (
                shared_initial_rgb_dir
                / f"frame_{frame_index:05d}.png"
            )

            frame_bgr = cv2.imread(
                str(shared_frame_path),
                cv2.IMREAD_COLOR,
            )
            if frame_bgr is None:
                raise RuntimeError(
                    "Could not read shared initial RGB frame: "
                    f"{shared_frame_path}"
                )

            # Preserve the diagnostic TD output layout while keeping the
            # exact same PNG bytes as the source BU first fixation.
            if save_rgb_frames:
                if shared_frame_path.resolve() != frame_path.resolve():
                    shutil.copy2(
                        shared_frame_path,
                        frame_path,
                    )
        else:
            scene.render.filepath = str(render_path)
            bpy.ops.render.render(write_still=True)

            frame_bgr = cv2.imread(
                str(render_path),
                cv2.IMREAD_COLOR,
            )
            if frame_bgr is None:
                raise RuntimeError(
                    f"Could not read rendered frame: {render_path}"
                )

        if show_windows:
            cv2.imshow("RGB render", frame_bgr)
            cv2.waitKey(1)

        event_count = 0
        attention_x = None
        attention_y = None
        attention_decision = None

        luminance = (
            cv2.cvtColor(
                frame_bgr,
                cv2.COLOR_BGR2LUV,
            )[:, :, 0]
            / 255.0
            * 1e4
        )

        if not dvs_initialized:
            dvs.init_image(luminance)
            dvs_initialized = True
        else:
            packet = dvs.update(luminance, dt_us)
            event_count = int(packet.i)

            # ActiveVisSim retains the full DVS stream, including events
            # generated while the camera is physically saccading.
            if global_events is not None:
                global_events.increase_ev(packet)

            if state == "STATE_FIXATE":
                if packet.i > 0:
                    xs = packet.x[: packet.i].astype(np.int32)
                    ys = packet.y[: packet.i].astype(np.int32)

                    valid = (
                        (0 <= xs)
                        & (xs < resolution)
                        & (0 <= ys)
                        & (ys < resolution)
                    )

                    # ActiveVisSim attention input is binary occupancy:
                    # at least one event at a pixel during the fixation.
                    attention_window[
                        0,
                        ys[valid],
                        xs[valid],
                    ] = 255

                    if simulate_foveation:
                        crop_size = int(
                            round(
                                resolution
                                * float(fov_percent)
                            )
                        )

                        event_crop_buffer(
                            event_crop,
                            packet,
                            resolution // 2,
                            resolution // 2,
                            crop_size,
                            crop_size,
                            ts_default_us=timestamp_us,
                            W=resolution,
                            H=resolution,
                        )

                        event_fov_buffer(
                            event_foveated,
                            packet,
                            resolution // 2,
                            resolution // 2,
                            float(fov_percent),
                            resolution,
                            resolution,
                            ts_default_us=timestamp_us,
                            rng=foveation_rng,
                            mode="resample_unique",
                        )

                fixation_elapsed_us += dt_us

                if fixation_elapsed_us >= fixation_us:
                    mask_path = (
                        dirs["masks"]
                        / f"mask_{frame_index:05d}.png"
                    )
                    use_shared_first_mask = (
                        shared_initial_mask_dir is not None
                        and frame_index == shared_initial_last_frame
                    )

                    if use_shared_first_mask:
                        shared_mask_path = (
                            shared_initial_mask_dir
                            / f"mask_{frame_index:05d}.png"
                        )
                        shared_mask_u8 = cv2.imread(
                            str(shared_mask_path),
                            cv2.IMREAD_GRAYSCALE,
                        )
                        if shared_mask_u8 is None:
                            raise RuntimeError(
                                "Could not read shared initial object mask: "
                                f"{shared_mask_path}"
                            )
                        object_mask = (shared_mask_u8 > 0).astype(np.uint8)
                        if shared_mask_path.resolve() != mask_path.resolve():
                            shutil.copy2(
                                shared_mask_path,
                                mask_path,
                            )
                    else:
                        object_mask = (
                            blender_scene.render_object_mask_current_view(
                                scene,
                                mask_path,
                            )
                        )
                        cv2.imwrite(
                            str(mask_path),
                            object_mask.astype(np.uint8) * 255,
                        )

                    if attention_mode == "top_down":
                        current_event_observation = (
                            blender_scene.eventbuffer_to_image(
                                event_foveated,
                                resolution,
                                resolution,
                            )
                        )
                        (
                            saliency_map,
                            salmax_coords,
                            probability_map,
                            _,
                            _,
                            attention_decision,
                        ) = run_hierarchical_attention(
                            attention_window,
                            net_attention,
                            device,
                            (resolution, resolution),
                            int(attention_num_pyr),
                            float(attention_beta),
                            object_mask,
                            current_event_observation,
                            apcltt_scorer,
                            num_candidates=int(attention_num_candidates),
                            generator=attention_generator,
                            candidate_generator=attention_candidate_generator,
                        )
                    else:
                        (
                            saliency_map,
                            salmax_coords,
                            probability_map,
                            _,
                            _,
                        ) = run_attention(
                            attention_window,
                            net_attention,
                            device,
                            (resolution, resolution),
                            int(attention_num_pyr),
                            float(attention_beta),
                            object_mask=object_mask,
                            generator=attention_generator,
                        )

                    attention_x = int(salmax_coords[1])
                    attention_y = int(salmax_coords[0])
                    # Exact action convention used by the original
                    # saccades_dxdy.dat and by the AP-CLTT dataloader.
                    cx = resolution // 2
                    cy = resolution // 2
                    fx = float(attention_x)
                    fy = float(attention_y)
                    action_dx = fx - float(cx)
                    action_dy = float(cy) - fy
                    saccades_dxdy.append(
                        [
                            timestamp_us,
                            fx,
                            fy,
                            action_dx,
                            action_dy,
                        ]
                    )

                    if attention_decision is not None:
                        serialisable_decision = {
                            "time_us": int(timestamp_us),
                            "selected_target_xy_px": [attention_x, attention_y],
                        }
                        for key, value in attention_decision.items():
                            if isinstance(value, np.ndarray):
                                serialisable_decision[key] = value.tolist()
                            elif isinstance(value, np.generic):
                                serialisable_decision[key] = value.item()
                            else:
                                serialisable_decision[key] = value
                        top_down_decisions.append(serialisable_decision)

                    if save_attention or show_windows:
                        raw_u8 = (
                            attention_window.detach()
                            .cpu()
                            .numpy()
                            .squeeze(0)
                        )
                        raw_u8 = np.clip(
                            raw_u8,
                            0,
                            255,
                        ).astype(np.uint8)

                        if attention_decision is None:
                            panel = make_attention_debug_panel(
                                raw_u8,
                                saliency_map,
                                probability_map,
                                object_mask,
                                attention_x,
                                attention_y,
                            )
                        else:
                            panel = make_hierarchical_attention_debug_panel(
                                raw_u8,
                                saliency_map,
                                probability_map,
                                object_mask,
                                attention_x,
                                attention_y,
                                attention_decision,
                            )

                        if save_attention:
                            attention_path = (
                                dirs["attention"]
                                / f"attention_{frame_index:05d}.png"
                            )
                            cv2.imwrite(
                                str(attention_path),
                                panel,
                            )

                        if show_windows:
                            cv2.imshow("Attention", panel)
                            cv2.waitKey(1)

                    if simulate_foveation:
                        event_crop_dat = (
                            dirs["event_crop"]
                            / f"ev_crop_{frame_index:05d}.dat"
                        )
                        event_crop.write(
                            str(event_crop_dat),
                            width=resolution,
                            height=resolution,
                        )

                        event_crop_png = (
                            dirs["event_crop"]
                            / f"ev_crop_{frame_index:05d}.png"
                        )
                        cv2.imwrite(
                            str(event_crop_png),
                            blender_scene.eventbuffer_to_image(
                                event_crop,
                                resolution,
                                resolution,
                            ),
                        )

                        event_fov_dat = (
                            dirs["event_fov"]
                            / f"ev_fov_{frame_index:05d}.dat"
                        )
                        event_foveated.write(
                            str(event_fov_dat),
                            width=resolution,
                            height=resolution,
                        )

                        event_fov_png = (
                            dirs["event_fov"]
                            / f"ev_fov_{frame_index:05d}.png"
                        )
                        cv2.imwrite(
                            str(event_fov_png),
                            blender_scene.eventbuffer_to_image(
                                event_foveated,
                                resolution,
                                resolution,
                            ),
                        )

                        event_frame = (
                            attention_window.detach()
                            .cpu()
                            .numpy()
                            .squeeze(0)
                        )
                        event_frame = np.clip(
                            event_frame,
                            0,
                            255,
                        ).astype(np.uint8)

                        # In the online pipeline the current fixation is
                        # always represented by the retinal centre. The
                        # selected target becomes central only after the
                        # physical saccade has completed.
                        center_x = resolution // 2
                        center_y = resolution // 2
                        crop_w = int(
                            round(
                                resolution
                                * float(fov_percent)
                            )
                        )
                        crop_h = crop_w

                        images = {
                            "lum_crop": foveate_crop(
                                event_frame,
                                center_x,
                                center_y,
                                crop_w,
                                crop_h,
                                pad_value=0,
                            ),
                            "lum_black": foveate_black(
                                event_frame,
                                center_x,
                                center_y,
                                sigma=float(
                                    foveation_black_sigma
                                ),
                            ),
                            "lum_blur": foveate_blur(
                                event_frame,
                                center_x,
                                center_y,
                                sigma0=float(
                                    foveation_sigma0
                                ),
                                sigma_max=float(
                                    foveation_sigma_max
                                ),
                                n_scales=int(
                                    foveation_scales
                                ),
                            ),
                            "rgb_crop": foveate_crop(
                                frame_bgr,
                                center_x,
                                center_y,
                                crop_w,
                                crop_h,
                                pad_value=(0, 0, 0),
                            ),
                            "rgb_black": foveate_black(
                                frame_bgr,
                                center_x,
                                center_y,
                                sigma=float(
                                    foveation_black_sigma
                                ),
                            ),
                            "rgb_blur": foveate_blur(
                                frame_bgr,
                                center_x,
                                center_y,
                                sigma0=float(
                                    foveation_sigma0
                                ),
                                sigma_max=float(
                                    foveation_sigma_max
                                ),
                                n_scales=int(
                                    foveation_scales
                                ),
                            ),
                        }

                        for key, image in images.items():
                            image_path = (
                                dirs[key]
                                / f"{key}_{frame_index:05d}.png"
                            )
                            cv2.imwrite(
                                str(image_path),
                                image,
                            )

                        # New fixation-specific buffers will start only
                        # after the physical saccade has finished.
                        event_crop = EventBuffer(
                            int(event_buffer_size)
                        )
                        event_foveated = EventBuffer(
                            int(event_buffer_size)
                        )

                    started = (
                        motion.queue_attention_saccade_to_pixel(
                            peak_x=attention_x,
                            peak_y=attention_y,
                            width=resolution,
                            height=resolution,
                            dt_s=dt_s,
                            duration_s=float(
                                saccade_time_s
                            ),
                        )
                    )

                    if not started:
                        raise RuntimeError(
                            "Could not start the "
                            "attention-driven saccade."
                        )

                    saccades_dang.append(
                        [
                            timestamp_us,
                            float(motion._sac_target_pan),
                            float(motion._sac_target_tilt),
                        ]
                    )

                    state = "STATE_SACCADE"
                    attention_window.zero_()
                    fixation_elapsed_us = 0

            elif state == "STATE_SACCADE":
                # DVS state and the global event stream keep updating,
                # but these events are not used for attention/foveation.
                if not motion.is_saccading:
                    state = "STATE_FIXATE"
                    attention_window.zero_()
                    fixation_elapsed_us = 0

            if event_display is not None:
                did_render = event_display.update(
                    packet,
                    dt_us,
                )
                if did_render and save_events:
                    event_path = (
                        dirs["event_vis"]
                        / f"events_{event_png_idx:05d}.png"
                    )
                    event_display.save_png(
                        str(event_path)
                    )
                    event_png_idx += 1

        if save_rgb_frames:
            metadata.append(
                {
                    "frame": frame_index,
                    "time_us": timestamp_us,
                    "state": state,
                    "events": event_count,
                    "object_x_px": object_x,
                    "object_y_px": object_y,
                    "attention_x_px": attention_x,
                    "attention_y_px": attention_y,
                    "attention_mode": attention_mode,
                    "initial_fixation_mode": initial_fixation_info["mode"],
                    "initial_reference_x_px": initial_x,
                    "initial_reference_y_px": initial_y,
                    "top_down_current_entropy": (
                        None if attention_decision is None
                        else attention_decision.get("current_entropy")
                    ),
                    "top_down_selected_information_gain": (
                        None if attention_decision is None
                        else float(
                            attention_decision["information_gain"][
                                attention_decision["selected_index"]
                            ]
                        )
                    ),
                    "top_down_observed_foveations": (
                        None if attention_decision is None
                        else attention_decision.get("observed_foveations")
                    ),
                    "top_down_selected_seed_disagreement": (
                        None
                        if (
                            attention_decision is None
                            or "future_seed_disagreement"
                            not in attention_decision
                        )
                        else float(
                            attention_decision[
                                "future_seed_disagreement"
                            ][attention_decision["selected_index"]]
                        )
                    ),
                    **motion_info,
                }
            )

    if show_windows:
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Save numerical outputs
    # ------------------------------------------------------------------
    metadata_path = None

    if save_rgb_frames and metadata:
        metadata_path = (
            output_dir
            / "frame_metadata.csv"
        )

        with metadata_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(
                    metadata[0].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(metadata)

    trajectory_path = output_dir / "trajectory.dat"
    np.savetxt(
        trajectory_path,
        trajectory,
        fmt=["%.0f", "%.6f", "%.6f"],
        header="t_us pan_rad tilt_rad",
        comments="",
    )

    saccades_dxdy_array = np.asarray(
        saccades_dxdy,
        dtype=np.float64,
    ).reshape(-1, 5)
    saccades_dxdy_path = output_dir / "saccades_dxdy.dat"
    np.savetxt(
        saccades_dxdy_path,
        saccades_dxdy_array,
        fmt=["%.0f", "%.6f", "%.6f", "%.6f", "%.6f"],
        header="t_us fx_px fy_px dx_px dy_px",
        comments="",
    )

    saccades_dang_array = np.asarray(
        saccades_dang,
        dtype=np.float64,
    ).reshape(-1, 3)
    saccades_dang_path = output_dir / "saccades_dang.dat"
    np.savetxt(
        saccades_dang_path,
        saccades_dang_array,
        fmt=["%.0f", "%.6f", "%.6f"],
        header="t_us pan_rad tilt_rad",
        comments="",
    )

    top_down_path = output_dir / "top_down_decisions.jsonl"
    if top_down_decisions:
        with top_down_path.open("w", encoding="utf-8") as file:
            for decision in top_down_decisions:
                file.write(json.dumps(decision) + "\n")

    events_path = None
    if save_events and global_events is not None:
        events_path = dirs["event_vis"] / "events.dat"
        global_events.write(
            str(events_path),
            width=resolution,
            height=resolution,
        )

    results = {
        "output_dir": str(output_dir),
        "frames_dir": (
            str(dirs["frames"]) if save_rgb_frames else None
        ),
        "masks_dir": str(dirs["masks"]),
        "events_visualization_dir": (
            str(dirs["event_vis"]) if save_events else None
        ),
        "attention_visualization_dir": (
            str(dirs["attention"]) if save_attention else None
        ),
        "gifs_dir": (
            str(dirs["gifs"]) if save_gifs else None
        ),
        "metadata_csv": (str(metadata_path)if metadata_path is not None else None),        
        "trajectory_dat": str(trajectory_path),
        "saccades_dxdy_dat": str(saccades_dxdy_path),
        "saccades_dang_dat": str(saccades_dang_path),
        # Compatibility alias for earlier HAV notebooks.
        "saccades_dat": str(saccades_dxdy_path),
        "top_down_decisions_jsonl": (
            str(top_down_path) if top_down_decisions else None
        ),
        "events_dat": (
            str(events_path) if events_path is not None else None
        ),
        "initial_fixation": initial_fixation_info,
        "initial_fixation_json": (
            str(initial_fixation_json_path)
            if initial_fixation_json_path is not None
            else None
        ),
        "initial_fixation_reference_png": (
            str(reference_marked_path) if save_initial_fixation else None
        ),
        "initial_fixated_view_png": (
            str(fixated_rgb_path) if save_initial_fixation else None
        ),
        "shared_initial_rgb_dir": (
            str(shared_initial_rgb_dir)
            if shared_initial_rgb_dir is not None
            else None
        ),
        "shared_initial_mask_dir": (
            str(shared_initial_mask_dir)
            if shared_initial_mask_dir is not None
            else None
        ),
        "shared_initial_last_frame": (
            int(shared_initial_last_frame)
            if shared_initial_rgb_dir is not None
            else None
        ),

        # Main sequence GIFs
        "rgb_gif": None,
        "events_gif": None,
        "attention_gif": None,

        # RGB foveations
        "rgb_crop_gif": None,
        "rgb_black_gif": None,
        "rgb_blur_gif": None,

        # ActiveVisSim calls these LUM foveations. In this implementation
        # they are generated from the binary fixation event window.
        "lum_crop_gif": None,
        "lum_black_gif": None,
        "lum_blur_gif": None,

        # Event-buffer foveations
        "event_crop_gif": None,
        "event_fov_gif": None,

        # Backwards-compatible aliases used by previous notebooks
        "rgb_foveation_gif": None,
        "event_foveation_gif": None,
    }

    # ------------------------------------------------------------------
    # GIFs with independent playback speeds
    # ------------------------------------------------------------------
    gif_specs = [
        # Main outputs
        (
            "rgb_gif",
            dirs["frames"],
            "rgb_sequence.gif",
            "frame_*.png",
            float(rgb_gif_fps),
        ),
        (
            "events_gif",
            dirs["event_vis"],
            "events.gif",
            "events_*.png",
            float(events_gif_fps),
        ),
        (
            "attention_gif",
            dirs["attention"],
            "attention.gif",
            "attention_*.png",
            float(attention_gif_fps),
        ),

        # RGB foveations
        (
            "rgb_crop_gif",
            dirs["rgb_crop"],
            "rgb_crop.gif",
            "rgb_crop_*.png",
            float(foveation_gif_fps),
        ),
        (
            "rgb_black_gif",
            dirs["rgb_black"],
            "rgb_black.gif",
            "rgb_black_*.png",
            float(foveation_gif_fps),
        ),
        (
            "rgb_blur_gif",
            dirs["rgb_blur"],
            "rgb_blur.gif",
            "rgb_blur_*.png",
            float(foveation_gif_fps),
        ),

        # ActiveVisSim LUM foveations (binary fixation event window)
        (
            "lum_crop_gif",
            dirs["lum_crop"],
            "lum_crop.gif",
            "lum_crop_*.png",
            float(foveation_gif_fps),
        ),
        (
            "lum_black_gif",
            dirs["lum_black"],
            "lum_black.gif",
            "lum_black_*.png",
            float(foveation_gif_fps),
        ),
        (
            "lum_blur_gif",
            dirs["lum_blur"],
            "lum_blur.gif",
            "lum_blur_*.png",
            float(foveation_gif_fps),
        ),

        # Event-buffer foveations
        (
            "event_crop_gif",
            dirs["event_crop"],
            "event_crop.gif",
            "ev_crop_*.png",
            float(foveation_gif_fps),
        ),
        (
            "event_fov_gif",
            dirs["event_fov"],
            "event_foveation.gif",
            "ev_fov_*.png",
            float(foveation_gif_fps),
        ),
    ]

    if save_gifs:
        for key, directory, filename, pattern, gif_fps in gif_specs:
            if list(directory.glob(pattern)):
                gif_path = dirs["gifs"] / filename
                blender_scene.pngs_to_gif(
                    directory,
                    gif_path,
                    fps=gif_fps,
                    pattern=pattern,
                )
                results[key] = str(gif_path)

    # Backwards-compatible names used by earlier notebook versions.
    results["rgb_foveation_gif"] = results["rgb_black_gif"]
    results["event_foveation_gif"] = results["event_fov_gif"]

    # Temporary files are implementation details only.
    if dirs["tmp"].exists():
        shutil.rmtree(
            dirs["tmp"],
            ignore_errors=True,
        )

    return results