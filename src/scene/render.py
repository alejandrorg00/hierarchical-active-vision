"""
Alejandro Rodriguez-Garcia 01/08/2026
    Online pipeline API:
        fixation -> DVS -> attention/foveation -> physical saccade -> fixation
        
"""
from __future__ import annotations


def _prepare_scene(
    object_path,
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

    obj = blender_scene.load_obj(scene, str(object_path), "toys")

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
    resolution=256,
    samples=1,
    use_gpu=True,
    gpu_index=0,
    object_target_size=0.45,
    object_azimuth_deg=315.0,
    object_elevation_deg=30.0,
    camera_position=(0.0, -0.25, 1.5),
    camera_target=(0.0, 0.0, 0.0),
    focal_length=50.0,
    sensor_width_mm=32.0,
    light_location=(0.0, 0.0, 5.0),
    light_size=10.0,
    light_strength=50.0,
    light_temperature=6000.0,
    seed=0,
):
    """Render one RGB frame with explicit tutorial parameters."""
    from pathlib import Path

    import bpy

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    scene, obj, camera = _prepare_scene(
        object_path=object_path,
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

    scene.render.filepath = str(output_path)
    bpy.ops.render.render(write_still=True)

    return {
        "image_path": str(output_path),
        "object_name": obj.name,
        "camera_name": camera.name,
    }


def render_camera_motion_sequence(
    object_path,
    output_dir,
    num_frames=100,
    fps=1000,
    resolution=256,
    samples=1,
    use_gpu=True,
    gpu_index=0,
    object_target_size=0.45,
    object_azimuth_deg=315.0,
    object_elevation_deg=30.0,
    camera_position=(0.0, -0.25, 2.0),
    camera_target=(0.0, 0.0, 0.0),
    focal_length=50.0,
    sensor_width_mm=32.0,
    light_location=(0.0, 0.0, 5.0),
    light_size=10.0,
    light_strength=50.0,
    light_temperature=6000.0,
    drift_sigma_deg=(0.10, 0.09),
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
    save_object_masks=False,
    save_debug=True,
    show_windows=False,
    clean_output=True,
    seed=0,
):
    """Run the online active-vision simulation frame by frame.

    Every fixation accumulates DVS events for ``fixation_time_s`` seconds.
    Attention and foveations are then computed around the current retinal
    centre, and the selected target launches a physical camera saccade lasting
    ``saccade_time_s`` seconds. Events generated during the physical saccade
    continue updating the global DVS stream, but are not accumulated for the
    next attention decision or its foveations, matching ActiveVisSim.

    This backend intentionally exposes no open-loop/closed-loop switch.
    """
    from pathlib import Path
    import csv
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
        run_attention,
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
    # Output folders
    # ------------------------------------------------------------------
    output_dir = Path(output_dir)

    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    dirs = {
        "frames": output_dir / "frames",
        "masks": output_dir / "masks",
        "event_vis": output_dir / "events" / "visualization",
        "attention": output_dir / "attention",
        "rgb_crop": output_dir / "foveation" / "RGB" / "crops",
        "rgb_black": output_dir / "foveation" / "RGB" / "fov_black",
        "rgb_blur": output_dir / "foveation" / "RGB" / "fov_blur",
        "lum_crop": output_dir / "foveation" / "LUM" / "crops",
        "lum_black": output_dir / "foveation" / "LUM" / "fov_black",
        "lum_blur": output_dir / "foveation" / "LUM" / "fov_blur",
        "event_crop": output_dir / "foveation" / "EVENTS" / "crops",
        "event_fov": output_dir / "foveation" / "EVENTS" / "fov_events",
        "tmp": output_dir / "tmp",
    }

    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Independent random streams
    # ------------------------------------------------------------------
    seed_sequence = np.random.SeedSequence(int(seed))
    (
        dvs_seed_sequence,
        motion_seed_sequence,
        foveation_seed_sequence,
        attention_seed_sequence,
    ) = seed_sequence.spawn(4)

    dvs_rng = np.random.default_rng(dvs_seed_sequence)
    foveation_rng = np.random.default_rng(foveation_seed_sequence)

    motion_seed = int(
        motion_seed_sequence.generate_state(
            1,
            dtype=np.uint32,
        )[0]
    )
    attention_seed = int(
        attention_seed_sequence.generate_state(
            1,
            dtype=np.uint32,
        )[0]
    )

    # ------------------------------------------------------------------
    # Scene and camera motion
    # ------------------------------------------------------------------
    scene, obj, camera = _prepare_scene(
        object_path=object_path,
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
        seed=motion_seed,
    )

    # ------------------------------------------------------------------
    # DVS
    # ------------------------------------------------------------------
    dvs = DvsSensor("Sensor", rng=dvs_rng)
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

    if dvs_noise_pos_path and dvs_noise_neg_path:
        dvs.init_bgn_hist(
            str(dvs_noise_pos_path),
            str(dvs_noise_neg_path),
        )

    # ------------------------------------------------------------------
    # Attention
    # ------------------------------------------------------------------
    torch.manual_seed(attention_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(attention_seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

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

    scene.frame_start = 0
    scene.frame_end = num_frames - 1
    scene.render.fps = fps

    global_events = EventBuffer(int(event_buffer_size))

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
        if save_debug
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
    saccades = []
    metadata = []

    # ------------------------------------------------------------------
    # Online frame-by-frame simulation
    # ------------------------------------------------------------------
    for frame_index in range(num_frames):
        scene.frame_set(frame_index)

        # Updates drift, microsaccades and any active attention saccade.
        motion_info = motion.update_time(dt_s)
        timestamp_us = frame_index * dt_us

        target_world = obj.matrix_world.translation
        object_x, object_y = blender_scene.world_to_pixel(
            scene,
            camera,
            target_world,
            resolution,
            resolution,
        )
        trajectory[frame_index] = [
            timestamp_us,
            object_x,
            object_y,
        ]

        frame_path = (
            dirs["frames"]
            / f"frame_{frame_index:05d}.png"
        )
        render_path = (
            frame_path
            if save_rgb_frames
            else dirs["tmp"] / "current.png"
        )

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

        if save_object_masks:
            mask_path = (
                dirs["masks"]
                / f"mask_{frame_index:05d}.png"
            )
            frame_mask = (
                blender_scene.render_object_mask_current_view(
                    scene,
                    mask_path,
                )
            )
            cv2.imwrite(
                str(mask_path),
                frame_mask.astype(np.uint8) * 255,
            )

        event_count = 0
        attention_x = None
        attention_y = None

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
                            mode="resample_unique",
                            rng=foveation_rng,
                        )

                fixation_elapsed_us += dt_us

                if fixation_elapsed_us >= fixation_us:
                    mask_path = (
                        dirs["tmp"]
                        / f"mask_{frame_index:05d}.png"
                    )
                    object_mask = (
                        blender_scene.render_object_mask_current_view(
                            scene,
                            mask_path,
                        )
                    )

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
                    )

                    attention_x = int(salmax_coords[1])
                    attention_y = int(salmax_coords[0])
                    saccades.append(
                        [
                            timestamp_us,
                            attention_x,
                            attention_y,
                        ]
                    )

                    if save_debug:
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

                        panel = make_attention_debug_panel(
                            raw_u8,
                            saliency_map,
                            probability_map,
                            object_mask,
                            attention_x,
                            attention_y,
                        )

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
                if did_render:
                    event_path = (
                        dirs["event_vis"]
                        / f"events_{event_png_idx:05d}.png"
                    )
                    event_display.save_png(
                        str(event_path)
                    )
                    event_png_idx += 1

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
                **motion_info,
            }
        )

    if show_windows:
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Save numerical outputs
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "frame_metadata.csv"
    if metadata:
        with metadata_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(metadata[0].keys()),
            )
            writer.writeheader()
            writer.writerows(metadata)

    trajectory_path = output_dir / "trajectory.dat"
    np.savetxt(
        trajectory_path,
        trajectory,
        fmt=["%.0f", "%.6f", "%.6f"],
        header="t_us x_px y_px",
        comments="",
    )

    saccades_path = output_dir / "attention_targets.dat"
    saccades_array = np.asarray(
        saccades,
        dtype=np.float64,
    ).reshape(-1, 3)
    np.savetxt(
        saccades_path,
        saccades_array,
        fmt=["%.0f", "%.6f", "%.6f"],
        header="t_us target_x_px target_y_px",
        comments="",
    )

    events_path = output_dir / "events.dat"
    global_events.write(
        str(events_path),
        width=resolution,
        height=resolution,
    )

    results = {
        "output_dir": str(output_dir),
        "frames_dir": str(dirs["frames"]),
        "masks_dir": (
            str(dirs["masks"])
            if save_object_masks
            else None
        ),
        "metadata_csv": str(metadata_path),
        "trajectory_dat": str(trajectory_path),
        "attention_targets_dat": str(saccades_path),
        "events_dat": str(events_path),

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

    for key, directory, filename, pattern, gif_fps in gif_specs:
        if list(directory.glob(pattern)):
            gif_path = directory / filename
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

    return results
