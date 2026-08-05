from pathlib import Path
import importlib.util

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "apcltt" / "datasets" / "fov_saccade.py"
SPEC = importlib.util.spec_from_file_location("hav_fov_saccade", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
_load_fixations = MODULE._load_fixations


def test_explicit_schema_keeps_central_action(tmp_path):
    path = tmp_path / "saccades.dat"
    path.write_text(
        "t_us target_x_px target_y_px dx_px dy_px\n"
        "1000 63.5 63.5 0.0 0.0\n"
        "2000 75.5 55.5 12.0 -8.0\n"
    )
    actions = _load_fixations(str(path))
    np.testing.assert_allclose(
        actions,
        np.array([[0.0, 0.0], [12.0, -8.0]], dtype=np.float32),
    )


def test_legacy_schema_drops_preallocated_zero_rows(tmp_path):
    path = tmp_path / "saccades.dat"
    path.write_text(
        "t_us dx_px dy_px\n"
        "0 0.0 0.0\n"
        "1000 75.5 55.5\n"
    )
    actions = _load_fixations(str(path))
    np.testing.assert_allclose(
        actions,
        np.array([[75.5, 55.5]], dtype=np.float32),
    )
