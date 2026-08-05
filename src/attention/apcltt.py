# -*- coding: utf-8 -*-
"""Inference utilities for the trained AP-CLTT forward model.

The bundled ``rf_predact_seed0`` checkpoint predicts a 128-dimensional future
latent from a current event foveation and a candidate eye movement. Its online
linear classifier operates on the 512-dimensional ResNet feature, so this
checkpoint cannot directly produce candidate-specific future class entropy.
The implemented top-down utility is therefore the predicted latent change

    1 - cosine(z_current, z_predicted_next)

which is a genuine action-conditioned score produced by the trained AP-CLTT
model.

The bundled checkpoint was trained from the legacy ActiveVisSim export in which
absolute target coordinates were stored under columns named ``dx_px, dy_px``.
Its action encoder must therefore receive ``[target_x_px, -target_y_px]``. New
checkpoints trained with the corrected schema can declare relative actions in
metadata. A future checkpoint containing ``predictive_classifier.*`` weights can
use ``score_mode='predictive_entropy'`` without changing the attention API.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class MLPHead(nn.Module):
    """MLP architecture used by the original AP-CLTT training repository."""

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


def build_rf_predact_model(num_classes: int = 70) -> nn.Module:
    """Reconstruct the architecture used by ``config/fov/rf_predact.yaml``."""

    model = resnet18(weights=None)
    model.fc = nn.Identity()

    model.add_module("projection", MLPHead(2, 512, 2048, 128))
    model.add_module("action_encoder", MLPHead(2, 2, 2048, 128))
    model.add_module("transition_predictor", MLPHead(2, 512 + 128, 2048, 128))
    model.add_module("target_projection", MLPHead(2, 512, 2048, 128))
    model.add_module("sup_lin", nn.Linear(512, int(num_classes)))
    return model


def _load_checkpoint_payload(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    try:
        payload = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:  # PyTorch < 2.6
        payload = torch.load(Path(path), map_location="cpu")

    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(payload)!r}")

    if "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        metadata = dict(payload.get("metadata", {}))
    elif "model" in payload:
        state_dict = payload["model"]
        metadata = dict(payload.get("metadata", {}))
    else:
        # Also accept a raw state_dict.
        state_dict = payload
        metadata = {}

    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint model entry is not a state_dict")

    return state_dict, metadata


@dataclass
class APCLTTScoreResult:
    candidate_actions_px: np.ndarray
    model_actions: np.ndarray
    current_entropy: float
    current_probabilities: np.ndarray
    current_projected_latent: np.ndarray
    predicted_latents: np.ndarray
    predicted_cosine_similarity: np.ndarray
    predicted_latent_change: np.ndarray
    utility: np.ndarray
    score_mode: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_actions_px": self.candidate_actions_px,
            "model_actions": self.model_actions,
            "current_entropy": self.current_entropy,
            "current_probabilities": self.current_probabilities,
            "current_projected_latent": self.current_projected_latent,
            "predicted_latents": self.predicted_latents,
            "predicted_cosine_similarity": self.predicted_cosine_similarity,
            "predicted_latent_change": self.predicted_latent_change,
            "utility": self.utility,
            "score_mode": self.score_mode,
        }


class APCLTTTopDownScorer:
    """Score candidate eye movements using the trained AP-CLTT forward model."""

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cpu",
        metadata: dict[str, Any] | None = None,
        score_mode: str = "latent_change",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.metadata = dict(metadata or {})
        self.score_mode = str(score_mode)

        if self.score_mode not in {"latent_change", "predictive_entropy"}:
            raise ValueError(
                "score_mode must be 'latent_change' or 'predictive_entropy'"
            )

        if self.score_mode == "predictive_entropy" and not hasattr(
            self.model, "predictive_classifier"
        ):
            raise ValueError(
                "This checkpoint has no 128->class predictive classifier. "
                "Use score_mode='latent_change' or train/export that head."
            )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        score_mode: str = "latent_change",
    ) -> "APCLTTTopDownScorer":
        state_dict, metadata = _load_checkpoint_payload(checkpoint_path)
        num_classes = int(
            metadata.get(
                "num_classes",
                state_dict["sup_lin.weight"].shape[0],
            )
        )
        model = build_rf_predact_model(num_classes=num_classes)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        allowed_missing = {
            key for key in missing if key.startswith("predictive_classifier.")
        }
        unresolved_missing = set(missing) - allowed_missing
        if unresolved_missing or unexpected:
            raise RuntimeError(
                f"Checkpoint/model mismatch. Missing={sorted(unresolved_missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(
            model=model,
            device=device,
            metadata=metadata,
            score_mode=score_mode,
        )

    @staticmethod
    def _prepare_observation(observation: np.ndarray | torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(observation):
            tensor = observation.detach().clone()
        else:
            array = np.asarray(observation)
            tensor = torch.from_numpy(array.copy())

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 3:
            # HWC -> CHW. CHW input is retained when first axis is 1 or 3.
            if tensor.shape[0] not in (1, 3) and tensor.shape[-1] in (1, 3, 4):
                tensor = tensor[..., :3].permute(2, 0, 1)
            elif tensor.shape[0] == 4:
                tensor = tensor[:3]
        elif tensor.ndim == 4:
            if tensor.shape[0] != 1:
                raise ValueError("Only one current observation is supported")
            tensor = tensor.squeeze(0)
        else:
            raise ValueError(f"Unexpected observation shape: {tuple(tensor.shape)}")

        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        if tensor.shape[0] != 3:
            raise ValueError(f"Expected one or three channels, got {tensor.shape[0]}")

        tensor = tensor.to(dtype=torch.float32)
        if tensor.max() > 1.5:
            tensor = tensor / 255.0
        tensor = tensor.clamp(0.0, 1.0).unsqueeze(0)
        tensor = F.interpolate(
            tensor,
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )
        return tensor

    def _prepare_actions(
        self,
        candidate_actions_px: np.ndarray | torch.Tensor,
        candidate_targets_xy_px: np.ndarray | torch.Tensor | None,
    ) -> torch.Tensor:
        actions = torch.as_tensor(candidate_actions_px, dtype=torch.float32)
        if actions.ndim != 2 or actions.shape[1] != 2:
            raise ValueError(
                f"candidate_actions_px must have shape [K,2], got {tuple(actions.shape)}"
            )

        action_encoding = str(
            self.metadata.get("action_encoding", "relative_displacement")
        )

        if action_encoding == "legacy_absolute_target":
            if candidate_targets_xy_px is None:
                raise ValueError(
                    "This checkpoint was trained with legacy absolute target "
                    "coordinates and requires candidate_targets_xy_px."
                )
            model_actions = torch.as_tensor(
                candidate_targets_xy_px,
                dtype=torch.float32,
            ).clone()
            if model_actions.shape != actions.shape:
                raise ValueError(
                    "candidate_targets_xy_px must have the same [K,2] shape "
                    "as candidate_actions_px"
                )
        elif action_encoding == "relative_displacement":
            model_actions = actions.clone()
        else:
            raise ValueError(f"Unknown action_encoding: {action_encoding}")

        # Original AP-CLTT dataset convention converts image y-down to y-up.
        model_actions[:, 1] *= -1.0
        return model_actions

    @torch.no_grad()
    def score_candidates(
        self,
        observation: np.ndarray | torch.Tensor,
        candidate_actions_px: np.ndarray | torch.Tensor,
        candidate_targets_xy_px: np.ndarray | torch.Tensor | None = None,
    ) -> APCLTTScoreResult:
        image = self._prepare_observation(observation).to(self.device)
        model_actions = self._prepare_actions(
            candidate_actions_px,
            candidate_targets_xy_px,
        ).to(self.device)

        h_current = self.model(image)
        z_current = self.model.target_projection(h_current)

        num_candidates = int(model_actions.shape[0])
        h_repeated = h_current.expand(num_candidates, -1)
        encoded_actions = self.model.action_encoder(model_actions)
        z_pred = self.model.transition_predictor(
            torch.cat([h_repeated, encoded_actions], dim=1)
        )

        similarity = F.cosine_similarity(
            F.normalize(z_pred, dim=1),
            F.normalize(z_current.expand_as(z_pred), dim=1),
            dim=1,
        )
        latent_change = 1.0 - similarity

        current_logits = self.model.sup_lin(h_current)
        current_probs = torch.softmax(current_logits, dim=1)
        current_entropy = -torch.sum(
            current_probs * torch.log(current_probs.clamp_min(1e-12)),
            dim=1,
        )

        if self.score_mode == "latent_change":
            utility = latent_change
        else:
            future_logits = self.model.predictive_classifier(z_pred)
            future_probs = torch.softmax(future_logits, dim=1)
            future_entropy = -torch.sum(
                future_probs * torch.log(future_probs.clamp_min(1e-12)),
                dim=1,
            )
            utility = current_entropy.expand_as(future_entropy) - future_entropy

        return APCLTTScoreResult(
            candidate_actions_px=torch.as_tensor(candidate_actions_px)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            model_actions=model_actions.detach().cpu().numpy().astype(np.float32),
            current_entropy=float(current_entropy.item()),
            current_probabilities=current_probs.squeeze(0).cpu().numpy().astype(np.float32),
            current_projected_latent=z_current.squeeze(0).cpu().numpy().astype(np.float32),
            predicted_latents=z_pred.cpu().numpy().astype(np.float32),
            predicted_cosine_similarity=similarity.cpu().numpy().astype(np.float32),
            predicted_latent_change=latent_change.cpu().numpy().astype(np.float32),
            utility=utility.cpu().numpy().astype(np.float32),
            score_mode=self.score_mode,
        )


def normalise_candidate_values(values: np.ndarray, method: str = "zscore") -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Candidate values must be one-dimensional")

    method = str(method).lower()
    if method == "none":
        return values
    if method == "zscore":
        std = float(values.std())
        if std < 1e-12:
            return np.zeros_like(values)
        return (values - float(values.mean())) / std
    if method == "minmax":
        span = float(values.max() - values.min())
        if span < 1e-12:
            return np.zeros_like(values)
        return (values - float(values.min())) / span
    raise ValueError("normalisation must be 'none', 'zscore', or 'minmax'")


def softmax_candidate_values(values: np.ndarray, alpha: float) -> np.ndarray:
    logits = float(alpha) * np.asarray(values, dtype=np.float64)
    logits = logits - logits.max()
    exp_logits = np.exp(logits)
    total = float(exp_logits.sum())
    if total <= 0 or not np.isfinite(total):
        return np.full(logits.shape, 1.0 / len(logits), dtype=np.float64)
    return exp_logits / total
