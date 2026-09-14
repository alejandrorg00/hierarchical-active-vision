# -*- coding: utf-8 -*-
"""Inference utilities for AP-CLTT hierarchical active vision.

The bundled AP-CLTT checkpoint maps a current event foveation and each
candidate eye movement to a predicted 128-dimensional future latent. Two
online top-down utilities are supported:

``latent_change``
    Select candidates predicted to change the current latent representation.

``cumulative_predictive_entropy``
    Maintain the sum of actually observed target latents. For every candidate,
    append its predicted future latent to that history, classify the resulting
    cumulative mean with an offline-trained 128->class linear probe, and score
    the candidate by the predicted reduction in class entropy.

The cumulative probe is trained after AP-CLTT. AP-CLTT remains frozen.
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
    """Reconstruct ``rf_predact`` for model-only checkpoint inference."""

    model = resnet18(weights=None)
    model.fc = nn.Identity()
    model.add_module("projection", MLPHead(2, 512, 2048, 128))
    model.add_module("action_encoder", MLPHead(2, 2, 2048, 128))
    model.add_module("transition_predictor", MLPHead(2, 512 + 128, 2048, 128))
    model.add_module("target_projection", MLPHead(2, 512, 2048, 128))
    model.add_module("sup_lin", nn.Linear(512, int(num_classes)))
    return model


class CumulativePredictiveProbe(nn.Module):
    """Standardized linear classifier over cumulative 128-D target latents."""

    def __init__(self, latent_dim: int = 128, num_classes: int = 70) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.register_buffer("feature_mean", torch.zeros(self.latent_dim))
        self.register_buffer("feature_std", torch.ones(self.latent_dim))
        self.register_buffer("temperature", torch.ones(()))
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)

    @torch.no_grad()
    def set_feature_statistics(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        eps: float = 1e-6,
    ) -> None:
        mean = torch.as_tensor(mean, dtype=torch.float32).flatten()
        std = torch.as_tensor(std, dtype=torch.float32).flatten().clamp_min(eps)
        if mean.numel() != self.latent_dim or std.numel() != self.latent_dim:
            raise ValueError(
                f"Expected {self.latent_dim}-D statistics, got "
                f"mean={mean.numel()}, std={std.numel()}"
            )
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        normalized = (latent - self.feature_mean) / self.feature_std.clamp_min(1e-6)
        return self.classifier(normalized) / self.temperature.clamp_min(1e-4)


def _load_checkpoint_payload(
    path: str | Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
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
        state_dict = payload
        metadata = {}

    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint model entry is not a state_dict")
    return state_dict, metadata


def load_cumulative_probe(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[CumulativePredictiveProbe, dict[str, Any]]:
    """Load a probe produced by ``training/train_cumulative_probe.py``."""

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict) or "probe_state_dict" not in payload:
        raise TypeError(f"Unsupported cumulative-probe checkpoint: {path}")

    metadata = dict(payload.get("metadata", {}))
    latent_dim = int(payload.get("latent_dim", metadata.get("latent_dim", 128)))
    num_classes = int(payload.get("num_classes", metadata.get("num_classes", 70)))
    probe = CumulativePredictiveProbe(latent_dim, num_classes)
    probe.load_state_dict(payload["probe_state_dict"], strict=True)
    return probe.to(device).eval(), metadata


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    log_probabilities = F.log_softmax(logits, dim=-1)
    probabilities = log_probabilities.exp()
    return -(probabilities * log_probabilities).sum(dim=-1)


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
    cumulative_current_entropy: float | None
    cumulative_future_entropy: np.ndarray
    cumulative_information_gain: np.ndarray
    cumulative_current_probabilities: np.ndarray
    cumulative_future_probabilities: np.ndarray
    observed_latent_count: int
    utility: np.ndarray
    score_mode: str

    def as_dict(self) -> dict[str, Any]:
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
        }


class APCLTTTopDownScorer:
    """Score candidate eye movements with a frozen AP-CLTT model."""

    VALID_SCORE_MODES = {
        "latent_change",
        "cumulative_predictive_entropy",
    }

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cpu",
        metadata: dict[str, Any] | None = None,
        score_mode: str = "latent_change",
        cumulative_probe: CumulativePredictiveProbe | None = None,
        cumulative_probe_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.metadata = dict(metadata or {})
        self.score_mode = str(score_mode).lower()
        self.cumulative_probe = (
            cumulative_probe.to(self.device).eval()
            if cumulative_probe is not None
            else None
        )
        self.cumulative_probe_metadata = dict(cumulative_probe_metadata or {})

        if self.score_mode not in self.VALID_SCORE_MODES:
            raise ValueError(
                f"score_mode must be one of {sorted(self.VALID_SCORE_MODES)}, "
                f"received {self.score_mode!r}"
            )
        if (
            self.score_mode == "cumulative_predictive_entropy"
            and self.cumulative_probe is None
        ):
            raise ValueError(
                "score_mode='cumulative_predictive_entropy' requires an "
                "offline-trained cumulative probe checkpoint."
            )

        self.reset_history()

    def reset_history(self) -> None:
        """Reset real observed-latent state at the beginning of a trajectory."""
        self._observed_latent_sum: torch.Tensor | None = None
        self._observed_latent_count = 0

    @property
    def observed_latent_count(self) -> int:
        return int(self._observed_latent_count)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        score_mode: str = "latent_change",
        cumulative_probe_path: str | Path | None = None,
    ) -> "APCLTTTopDownScorer":
        state_dict, metadata = _load_checkpoint_payload(checkpoint_path)
        num_classes = int(
            metadata.get("num_classes", state_dict["sup_lin.weight"].shape[0])
        )
        model = build_rf_predact_model(num_classes=num_classes)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint/model mismatch. Missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        cumulative_probe = None
        cumulative_probe_metadata: dict[str, Any] = {}
        if cumulative_probe_path is not None:
            cumulative_probe, cumulative_probe_metadata = load_cumulative_probe(
                cumulative_probe_path,
                device=device,
            )

        return cls(
            model=model,
            device=device,
            metadata=metadata,
            score_mode=score_mode,
            cumulative_probe=cumulative_probe,
            cumulative_probe_metadata=cumulative_probe_metadata,
        )

    @staticmethod
    def _prepare_observation(
        observation: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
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
            raise ValueError(f"Unexpected observation shape: {tuple(tensor.shape)}")

        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        if tensor.shape[0] != 3:
            raise ValueError(f"Expected one or three channels, got {tensor.shape[0]}")

        tensor = tensor.to(dtype=torch.float32)
        if tensor.numel() and tensor.max() > 1.5:
            tensor = tensor / 255.0
        tensor = tensor.clamp(0.0, 1.0).unsqueeze(0)
        return F.interpolate(
            tensor,
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )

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
            self.metadata.get("action_encoding", "legacy_absolute_target")
        )
        if action_encoding == "legacy_absolute_target":
            if candidate_targets_xy_px is None:
                raise ValueError(
                    "This checkpoint requires candidate_targets_xy_px because it "
                    "was trained with legacy absolute targets."
                )
            model_actions = torch.as_tensor(
                candidate_targets_xy_px,
                dtype=torch.float32,
            ).clone()
            if model_actions.shape != actions.shape:
                raise ValueError(
                    "candidate_targets_xy_px must have the same [K,2] shape as "
                    "candidate_actions_px"
                )
        elif action_encoding == "relative_displacement":
            model_actions = actions.clone()
        else:
            raise ValueError(f"Unknown action_encoding: {action_encoding}")

        model_actions[:, 1] *= -1.0  # image y-down -> model y-up
        return model_actions

    @torch.inference_mode()
    def encode_target_latent(
        self,
        observation: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        image = self._prepare_observation(observation).to(self.device)
        return self.model.target_projection(self.model(image))

    @torch.inference_mode()
    def score_candidates(
        self,
        observation: np.ndarray | torch.Tensor,
        candidate_actions_px: np.ndarray | torch.Tensor,
        candidate_targets_xy_px: np.ndarray | torch.Tensor | None = None,
        update_history: bool = True,
    ) -> APCLTTScoreResult:
        image = self._prepare_observation(observation).to(self.device)
        model_actions = self._prepare_actions(
            candidate_actions_px,
            candidate_targets_xy_px,
        ).to(self.device)

        h_current = self.model(image)
        z_current = self.model.target_projection(h_current)

        num_candidates = int(model_actions.shape[0])
        encoded_actions = self.model.action_encoder(model_actions)
        z_pred = self.model.transition_predictor(
            torch.cat([h_current.expand(num_candidates, -1), encoded_actions], dim=1)
        )

        similarity = F.cosine_similarity(
            F.normalize(z_pred, dim=1),
            F.normalize(z_current.expand_as(z_pred), dim=1),
            dim=1,
        )
        latent_change = 1.0 - similarity

        current_logits_512 = self.model.sup_lin(h_current)
        current_probs_512 = torch.softmax(current_logits_512, dim=1)
        current_entropy_512 = entropy_from_logits(current_logits_512)[0]

        previous_sum = self._observed_latent_sum
        current_sum = z_current.squeeze(0).detach().clone()
        if previous_sum is not None:
            current_sum = previous_sum + current_sum
        current_count = self._observed_latent_count + 1

        cumulative_current_entropy: float | None = None
        cumulative_future_entropy = torch.empty(0, device=self.device)
        cumulative_information_gain = torch.empty(0, device=self.device)
        cumulative_current_probs = torch.empty(0, device=self.device)
        cumulative_future_probs = torch.empty(0, device=self.device)

        if self.score_mode == "latent_change":
            utility = latent_change
        else:
            assert self.cumulative_probe is not None
            current_mean = current_sum.unsqueeze(0) / float(current_count)
            candidate_means = (
                current_sum.unsqueeze(0) + z_pred
            ) / float(current_count + 1)

            cumulative_current_logits = self.cumulative_probe(current_mean)
            cumulative_future_logits = self.cumulative_probe(candidate_means)
            current_entropy_t = entropy_from_logits(cumulative_current_logits)[0]
            cumulative_future_entropy = entropy_from_logits(cumulative_future_logits)
            cumulative_information_gain = (
                current_entropy_t.expand_as(cumulative_future_entropy)
                - cumulative_future_entropy
            )
            cumulative_current_entropy = float(current_entropy_t.item())
            cumulative_current_probs = torch.softmax(
                cumulative_current_logits,
                dim=1,
            ).squeeze(0)
            cumulative_future_probs = torch.softmax(
                cumulative_future_logits,
                dim=1,
            )
            utility = cumulative_information_gain

        if update_history:
            self._observed_latent_sum = current_sum.detach().clone()
            self._observed_latent_count = current_count

        def np32(tensor: torch.Tensor) -> np.ndarray:
            return tensor.detach().cpu().numpy().astype(np.float32)

        return APCLTTScoreResult(
            candidate_actions_px=np.asarray(candidate_actions_px, dtype=np.float32),
            model_actions=np32(model_actions),
            current_entropy=float(current_entropy_512.item()),
            current_probabilities=np32(current_probs_512.squeeze(0)),
            current_projected_latent=np32(z_current.squeeze(0)),
            predicted_latents=np32(z_pred),
            predicted_cosine_similarity=np32(similarity),
            predicted_latent_change=np32(latent_change),
            cumulative_current_entropy=cumulative_current_entropy,
            cumulative_future_entropy=np32(cumulative_future_entropy),
            cumulative_information_gain=np32(cumulative_information_gain),
            cumulative_current_probabilities=np32(cumulative_current_probs),
            cumulative_future_probabilities=np32(cumulative_future_probs),
            observed_latent_count=int(current_count),
            utility=np32(utility),
            score_mode=self.score_mode,
        )


def normalise_candidate_values(values: np.ndarray, method: str = "zscore") -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Candidate values must be one-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("Candidate values contain NaN or infinity")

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
