# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 01/08/2026
    Online active-vision camera motion with drift, microsaccades and attention-driven saccades.
    
"""
from __future__ import annotations

import math
import numpy as np
from mathutils import Quaternion, Vector


class ActiveVisCameraMotion:
    """Drift, microsaccades and attention-driven saccades.

    The state updates and pixel-to-angle conversion follow
    ``ActiveVisSim/src/dvs_sensor_blender.py``.

    This class receives a Blender camera instead of inheriting
    from the DVS sensor.
    """

    def __init__(
        self,
        camera,
        drift_sigma_deg=(0.01, 0.009),
        microsaccade_rate_hz=10.0,
        microsaccade_amp_deg=(0.2, 1.0),
        microsaccade_dur_ms=(10, 30),
        drift_freeze_during_ms=True,
        seed=0,
    ):

        self.cam = camera
        self._base_rotation = camera.rotation_quaternion.copy()

        self.position = np.asarray(camera.location, dtype=float)
        self.speed = np.zeros(3, dtype=float)

        self._base_pan = 0.0
        self._base_tilt = 0.0

        self._drift_pan = 0.0
        self._drift_tilt = 0.0
        self._drift_sigma_pan = math.radians(float(drift_sigma_deg[0]))
        self._drift_sigma_tilt = math.radians(float(drift_sigma_deg[1]))

        self._ms_rate_hz = float(microsaccade_rate_hz)
        self._ms_amp_deg = tuple(float(v) for v in microsaccade_amp_deg)
        self._ms_dur_ms = tuple(float(v) for v in microsaccade_dur_ms)
        self._ms_active = False
        self._ms_frames_left = 0
        self._ms_pan_step = 0.0
        self._ms_tilt_step = 0.0
        self._ms_pan = 0.0
        self._ms_tilt = 0.0
        self._freeze_drift_during_ms = bool(drift_freeze_during_ms)

        self._sac_active = False
        self._sac_frames_left = 0
        self._sac_pan_step = 0.0
        self._sac_tilt_step = 0.0
        self._sac_pan = 0.0
        self._sac_tilt = 0.0
        self._sac_target_pan = 0.0
        self._sac_target_tilt = 0.0

        self._rng = np.random.default_rng(int(seed))

    @property
    def is_saccading(self):
        return bool(self._sac_active)

    @property
    def is_microsaccading(self):
        return bool(self._ms_active)

    def get_eye_angles(self):
        """Current controller pan/tilt in radians."""
        pan = float(
            self._base_pan
            + self._drift_pan
            + self._ms_pan
            + self._sac_pan
        )
        tilt = float(
            self._base_tilt
            + self._drift_tilt
            + self._ms_tilt
            + self._sac_tilt
        )
        return pan, tilt

    def get_eye_pixel(self, width, height):
        """Map the current controller angles back to retinal pixels."""
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        ax = float(self.cam.data.angle_x)
        ay = float(self.cam.data.angle_y)
        pan, tilt = self.get_eye_angles()

        dx = cx * (math.tan(pan) / (math.tan(ax / 2.0) + 1e-12))
        dy = cy * (-math.tan(tilt) / (math.tan(ay / 2.0) + 1e-12))
        x_px = float(np.clip(cx + dx, 0.0, width - 1.0))
        y_px = float(np.clip(cy + dy, 0.0, height - 1.0))
        return x_px, y_px

    def pixel_to_angle(self, x_px, y_px, width, height):
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        ax = float(self.cam.data.angle_x)
        ay = float(self.cam.data.angle_y)
        dx = (x_px - cx) / cx
        dy = (y_px - cy) / cy
        pan = math.atan(dx * math.tan(ax / 2.0))
        tilt = -math.atan(dy * math.tan(ay / 2.0))
        return pan, tilt

    def _apply_camera_rotation(self):
        """Apply the current base and transient pan/tilt components."""
        pan = float(
            self._base_pan + self._drift_pan + self._ms_pan + self._sac_pan
        )
        tilt = float(
            self._base_tilt + self._drift_tilt + self._ms_tilt + self._sac_tilt
        )
        q_pan = Quaternion((0.0, 1.0, 0.0), pan)
        q_tilt = Quaternion((1.0, 0.0, 0.0), tilt)
        self.cam.rotation_mode = "QUATERNION"
        self.cam.rotation_quaternion = self._base_rotation @ q_pan @ q_tilt
        return pan, tilt

    def set_initial_fixation_to_pixel(
        self,
        target_x,
        target_y,
        width,
        height,
    ):
        """Instantaneously centre a pixel from the reference camera view.

        ``target_x`` and ``target_y`` are measured in the automatically rendered
        reference view whose optical axis is defined by ``camera_target``. The camera position
        is unchanged. Instead, the corresponding angular offset becomes the
        new base orientation before the first simulated fixation begins.
        """
        if self._sac_active or self._ms_active:
            raise RuntimeError(
                "Initial fixation must be set before a saccade or "
                "microsaccade is active."
            )

        pan_off, tilt_off = self.pixel_to_angle(
            target_x,
            target_y,
            width,
            height,
        )

        # Same sign convention as queue_attention_saccade_to_pixel().
        applied_pan = -float(pan_off)
        applied_tilt = float(tilt_off)

        self._base_pan += applied_pan
        self._base_tilt += applied_tilt
        self._apply_camera_rotation()

        return {
            "target_x_px": float(target_x),
            "target_y_px": float(target_y),
            "applied_pan_rad": applied_pan,
            "applied_tilt_rad": applied_tilt,
            "applied_pan_deg": math.degrees(applied_pan),
            "applied_tilt_deg": math.degrees(applied_tilt),
        }

    def queue_attention_saccade_to_pixel(
        self,
        peak_x,
        peak_y,
        width,
        height,
        dt_s,
        duration_s=0.05,
    ):
        if self._sac_active:
            return False

        pan_off, tilt_off = self.pixel_to_angle(
            peak_x, peak_y, width, height
        )
        pan = -pan_off
        tilt = tilt_off
        frames = max(1, int(round(float(duration_s) / float(dt_s))))

        self._sac_pan = 0.0
        self._sac_tilt = 0.0
        self._sac_pan_step = pan / frames
        self._sac_tilt_step = tilt / frames
        self._sac_frames_left = frames
        self._sac_active = True
        self._sac_target_pan = pan
        self._sac_target_tilt = tilt
        return True

    def update_time(self, dt):
        dt = float(dt)
        self.position = self.position + self.speed * dt
        self.cam.location = Vector(self.position.tolist())

        freeze_drift = (
            (self._freeze_drift_during_ms and self._ms_active)
            or self._sac_active
        )
        if not freeze_drift:
            self._drift_pan += float(
                self._rng.normal(0.0, self._drift_sigma_pan)
            )
            self._drift_tilt += float(
                self._rng.normal(0.0, self._drift_sigma_tilt)
            )

        if (not self._ms_active) and (not self._sac_active):
            if (
                self._ms_rate_hz > 0.0
                and self._rng.random() < self._ms_rate_hz * dt
            ):
                dur_ms = int(
                    self._rng.integers(
                        int(self._ms_dur_ms[0]),
                        int(self._ms_dur_ms[1]) + 1,
                    )
                )
                frames = max(1, int(round((dur_ms / 1000.0) / dt)))
                amp = float(
                    math.radians(
                        self._rng.uniform(
                            float(self._ms_amp_deg[0]),
                            float(self._ms_amp_deg[1]),
                        )
                    )
                )
                phi = float(self._rng.uniform(0.0, 2.0 * math.pi))
                self._ms_pan_step = (amp * math.cos(phi)) / frames
                self._ms_tilt_step = (amp * math.sin(phi)) / frames
                self._ms_frames_left = frames
                self._ms_active = True

        if self._ms_active:
            self._ms_pan += self._ms_pan_step
            self._ms_tilt += self._ms_tilt_step
            self._ms_frames_left -= 1
            if self._ms_frames_left <= 0:
                self._ms_active = False

        if self._sac_active:
            self._sac_pan += self._sac_pan_step
            self._sac_tilt += self._sac_tilt_step
            self._sac_frames_left -= 1
            if self._sac_frames_left <= 0:
                self._sac_active = False
                self._base_pan += float(self._sac_target_pan)
                self._base_tilt += float(self._sac_target_tilt)
                self._sac_pan = 0.0
                self._sac_tilt = 0.0
                self._sac_pan_step = 0.0
                self._sac_tilt_step = 0.0
                self._sac_target_pan = 0.0
                self._sac_target_tilt = 0.0

        pan, tilt = self._apply_camera_rotation()

        return {
            "pan_rad": pan,
            "tilt_rad": tilt,
            "pan_deg": math.degrees(pan),
            "tilt_deg": math.degrees(tilt),
            "drift_pan_deg": math.degrees(self._drift_pan),
            "drift_tilt_deg": math.degrees(self._drift_tilt),
            "microsaccade_pan_deg": math.degrees(self._ms_pan),
            "microsaccade_tilt_deg": math.degrees(self._ms_tilt),
            "saccade_pan_deg": math.degrees(self._sac_pan),
            "saccade_tilt_deg": math.degrees(self._sac_tilt),
            "is_microsaccading": self._ms_active,
            "is_saccading": self._sac_active,
        }