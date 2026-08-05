from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attention.attention import sample_attention_candidates


def test_candidates_respect_mask_and_separation():
    probs = np.ones((32, 32), dtype=np.float32)
    mask = np.zeros_like(probs, dtype=np.uint8)
    mask[8:24, 8:24] = 1
    candidates, weights = sample_attention_candidates(
        probs,
        num_candidates=5,
        object_mask=mask,
        min_distance_px=4,
        rng=np.random.default_rng(0),
    )
    assert len(candidates) == 5
    assert len(weights) == 5
    for row, col in candidates:
        assert mask[row, col] == 1
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            assert np.linalg.norm(candidates[i] - candidates[j]) >= 4
