from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from attention.apcltt import APCLTTTopDownScorer


def test_bundled_checkpoint_scores_actions():
    checkpoint = ROOT / "models" / "apcltt" / "rf_predact_seed0" / "epoch_99_model.pt"
    scorer = APCLTTTopDownScorer.from_checkpoint(checkpoint, device="cpu")
    observation = np.zeros((128, 128), dtype=np.uint8)
    observation[48:80, 58:70] = 255
    actions = np.array([[12, 0], [-12, 0], [0, 12], [0, -12]], dtype=np.float32)
    centre = np.array([63.5, 63.5], dtype=np.float32)
    targets = actions + centre
    result = scorer.score_candidates(
        observation,
        actions,
        candidate_targets_xy_px=targets,
    )
    assert result.predicted_latents.shape == (4, 128)
    assert result.utility.shape == (4,)
    assert np.isfinite(result.utility).all()
    assert np.isclose(result.current_probabilities.sum(), 1.0)
