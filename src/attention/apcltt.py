# -*- coding: utf-8 -*-
"""Frozen AP-AA predictive novelty, independently evaluated per training seed."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


# =============================================================================
# AP-CLTT architecture reconstruction
# =============================================================================


class MLPHead(nn.Module):
    """MLP architecture used by the AP-CLTT training repository."""

    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: int,
        out_features: int,
        bias: bool = False,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        for layer_idx in range(int(num_layers)):
            in_dim = in_features if layer_idx == 0 else hidden_features
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_features, bias=bias),
                    nn.BatchNorm1d(hidden_features),
                    nn.ReLU(inplace=True),
                ]
            )

        layers.append(nn.Linear(hidden_features, out_features))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _torch_load(path: str | Path):
    path = Path(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.6
        return torch.load(path, map_location="cpu")


def _looks_like_state_dict(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and len(obj) > 0
        and all(isinstance(key, str) for key in obj.keys())
        and any(torch.is_tensor(value) for value in obj.values())
    )


def _clean_state_dict_keys(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remove wrappers introduced by Fabric/DDP without altering module names."""
    cleaned: dict[str, torch.Tensor] = {}
    prefixes = (
        "module.",
        "_forward_module.",
        "model.",
    )

    for key, value in state_dict.items():
        new_key = str(key)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        cleaned[new_key] = value

    return cleaned


def load_ap_state_dict(
    checkpoint_path: str | Path,
) -> dict[str, torch.Tensor]:
    """Load AP-CLTT checkpoints saved by the training repository/Fabric."""
    payload = _torch_load(checkpoint_path)

    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in payload and _looks_like_state_dict(payload[key]):
                return _clean_state_dict_keys(payload[key])

        if "model" in payload:
            saved_model = payload["model"]

            if _looks_like_state_dict(saved_model):
                return _clean_state_dict_keys(saved_model)

            if hasattr(saved_model, "module"):
                saved_model = saved_model.module
            if hasattr(saved_model, "_forward_module"):
                saved_model = saved_model._forward_module
            if isinstance(saved_model, nn.Module):
                return _clean_state_dict_keys(saved_model.state_dict())

        if _looks_like_state_dict(payload):
            return _clean_state_dict_keys(payload)

    raise TypeError(
        f"Unsupported AP-CLTT checkpoint format: {checkpoint_path}"
    )


def _np32(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float32)


# =============================================================================
# Shared input preparation
# =============================================================================


def _prepare_observation(
    observation: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Match the event-image test transform: RGB expansion + ToTensor."""
    if torch.is_tensor(observation):
        tensor = observation.detach().clone()
    else:
        tensor = torch.from_numpy(np.asarray(observation).copy())

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3:
        if tensor.shape[0] not in (1, 3) and tensor.shape[-1] in (1, 3, 4):
            tensor = tensor[..., :3].permute(2, 0, 1)
        elif tensor.shape[0] == 4:
            tensor = tensor[:3]
    elif tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError("Only one current observation is supported")
        tensor = tensor.squeeze(0)
    else:
        raise ValueError(
            f"Unexpected observation shape: {tuple(tensor.shape)}"
        )

    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    if tensor.shape[0] != 3:
        raise ValueError(
            f"Expected one or three channels, got {tensor.shape[0]}"
        )

    is_uint8 = tensor.dtype == torch.uint8
    tensor = tensor.to(dtype=torch.float32)
    if is_uint8 or (tensor.numel() and tensor.max() > 1.5):
        tensor = tensor / 255.0
    tensor = tensor.clamp(0.0, 1.0).unsqueeze(0)

    # Training uses 128x128 event images. This is a no-op for the canonical
    # simulator resolution, but keeps the inference contract explicit.
    return F.interpolate(
        tensor,
        size=(128, 128),
        mode="bilinear",
        align_corners=False,
    )


def _prepare_actions(
    actions_px: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    actions = torch.as_tensor(
        actions_px,
        dtype=torch.float32,
    )
    if actions.ndim != 2 or actions.shape[1] != 2:
        raise ValueError(
            "actions_px must have shape [n_actions,2], got "
            f"{tuple(actions.shape)}"
        )
    if actions.shape[0] < 1:
        raise ValueError("At least one action is required")
    if not torch.isfinite(actions).all():
        raise ValueError("actions_px contains NaN/inf")
    return actions


def load_predictive_novelty_model(checkpoint_path, device="cpu"):
    """Load the frozen visual encoder and predictive heads from the selected checkpoint."""
    path = Path(checkpoint_path)
    state = load_ap_state_dict(path)
    model = resnet18(weights=None)
    model.fc = nn.Identity()
    for role in ("action_encoder", "transition_predictor", "target_projection"):
        prefix = role + ".layers."
        linear = sorted((int(k[len(prefix):].split(".")[0]), v) for k,v in state.items()
                        if k.startswith(prefix) and k.endswith(".weight") and v.ndim == 2)
        if len(linear) < 2:
            raise ValueError(f"{path}: missing predictive head {role}")
        first, last = linear[0][1], linear[-1][1]
        model.add_module(role, MLPHead(len(linear)-1, first.shape[1], first.shape[0],
                                       last.shape[0], bias=(prefix+"0.bias" in state)))
    model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
    return model.eval().requires_grad_(False).to(device)


class APCLTTNoveltyScorer:
    """Compute minimum cosine distance to real observations, averaged by seed.

    Each model retains its own latent space. History contains only observed
    target projections, never predictions. One observe() per completed fixation.
    No C_y decoder and no spatial state or inhibition of return.
    """
    def __init__(self, models, device="cpu"):
        self.device = torch.device(device)
        self.models = [m.eval().requires_grad_(False).to(self.device) for m in models]
        if not self.models:
            raise ValueError("At least one model is required")
        self.reset()

    @classmethod
    def from_checkpoints(cls, checkpoint_paths, device="cpu"):
        return cls([load_predictive_novelty_model(p, device) for p in checkpoint_paths], device)

    def reset(self):
        self.history = []
        self.current_h = None

    @torch.inference_mode()
    def encode(self, observation):
        # Match the notebook's event uint8 -> 3 channels -> [0,1] transform.
        x = _prepare_observation(observation).to(self.device)
        h = [m(x) for m in self.models]
        y = torch.stack([m.target_projection(v)[0] for m,v in zip(self.models,h)])
        self._validate_latents(y)
        return h,y

    @staticmethod
    def _validate_latents(tensor):
        if not torch.isfinite(tensor).all() or (tensor.norm(dim=-1) == 0).any():
            raise ValueError("Cosine distance requires finite nonzero latents")

    @torch.inference_mode()
    def observe(self, observation):
        self.current_h, y = self.encode(observation)
        self.history.append(y)
        return _np32(y)

    @torch.inference_mode()
    def score_actions(self, actions_px):
        if self.current_h is None or not self.history:
            raise RuntimeError("Call observe() before scoring actions")
        a = _prepare_actions(actions_px).to(self.device)
        guesses = torch.stack([m.transition_predictor(torch.cat((h.expand(len(a),-1),m.action_encoder(a)),1))
                               for m,h in zip(self.models,self.current_h)])
        seen = torch.stack(self.history,dim=1)
        self._validate_latents(guesses)
        self._validate_latents(seen)
        sim = F.normalize(guesses,dim=-1) @ F.normalize(seen,dim=-1).transpose(1,2)
        by_seed = 1-sim.amax(dim=2).clamp(-1,1)
        return _np32(by_seed), _np32(by_seed.mean(dim=0))

    @torch.inference_mode()
    def novelty_map(self, object_mask, batch_size=1024):
        """Evaluate every admissible retinal action, no interpolation or sampling.

        Return [model,H,W] and [H,W]; outside mask is NaN (undefined).
        The action convention is dx=col-W//2, dy=H//2-row.
        """
        mask = np.asarray(object_mask, dtype=bool)
        H, W = mask.shape
        if (H,W) != (128,128):
            raise ValueError("AP-AA action coordinates were trained at 128x128")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rows, cols = np.where(mask)
        if not len(rows):
            raise ValueError("Empty object mask")
        actions = np.column_stack((cols-W//2, H//2-rows)).astype(np.float32)
        maps = np.full((len(self.models),H,W), np.nan, dtype=np.float32)
        mean_map = np.full((H,W), np.nan, dtype=np.float32)
        for start in range(0,len(actions),batch_size):
            sl = slice(start,start+batch_size)
            by_seed, mean = self.score_actions(actions[sl])
            maps[:,rows[sl],cols[sl]] = by_seed
            mean_map[rows[sl],cols[sl]] = mean
        return maps, mean_map

    def observed_latents(self):
        if not self.history:
            raise RuntimeError("No observed fixations")
        return _np32(torch.stack(self.history,dim=1))
