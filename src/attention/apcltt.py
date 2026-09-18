# -*- coding: utf-8 -*-
"""Frozen AP-CLTT inference for hierarchical active vision.

This module contains only the controller required by the closed-loop test:

    current real event foveation s_t
        -> h_t = backbone(s_t)
        -> for every candidate action a_k:
           yhat_(t+1,k) = transition_predictor([h_t, action_encoder(a_k)])
        -> C_y(yhat_(t+1,k))
        -> predicted class entropy H_k

The caller selects ``argmin(H_k)``. No spatial prior, action-magnitude term,
normalisation, temperature/alpha policy, cumulative history, or inhibition of
return is implemented here.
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


def build_rf_predact_model(num_classes: int) -> nn.Module:
    """Reconstruct the trained AP-CLTT ResNet-18 + heads."""
    model = resnet18(weights=None)
    model.fc = nn.Identity()

    # SimCLR projection retained because it is present in the saved state dict.
    model.add_module("projection", MLPHead(2, 512, 2048, 128))

    # AP-CLTT action-predictive modules.
    model.add_module("action_encoder", MLPHead(2, 2, 2048, 128))
    model.add_module(
        "transition_predictor",
        MLPHead(2, 512 + 128, 2048, 128),
    )
    model.add_module("target_projection", MLPHead(2, 512, 2048, 128))

    # Experiment-2 supervised linear readout; retained for checkpoint parity.
    model.add_module("sup_lin", nn.Linear(512, int(num_classes)))
    return model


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


def load_semantic_decoder(
    decoder_path: str | Path,
    device: str | torch.device,
) -> tuple[nn.Linear, dict[str, Any]]:
    """Load Experiment-4 C_y trained on real target-projection latents."""
    payload = _torch_load(decoder_path)

    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise TypeError(
            f"Unsupported C_y checkpoint format: {decoder_path}"
        )

    if bool(payload.get("standardized", False)):
        raise ValueError(
            "This controller expects the Experiment-4 non-standardized C_y."
        )

    in_features = int(payload["in_features"])
    n_classes = int(payload["n_classes"])

    decoder = nn.Linear(in_features, n_classes)
    decoder.load_state_dict(payload["state_dict"], strict=True)
    decoder = decoder.to(device).eval()

    for parameter in decoder.parameters():
        parameter.requires_grad_(False)

    return decoder, dict(payload)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Categorical Shannon entropy in nats for each row of logits."""
    log_probabilities = F.log_softmax(logits, dim=-1)
    probabilities = log_probabilities.exp()
    return -(probabilities * log_probabilities).sum(dim=-1)


@dataclass
class APCLTTScoreResult:
    """Top-down semantic quantities for one candidate set."""

    candidate_actions_px: np.ndarray
    current_entropy: float
    current_probabilities: np.ndarray
    current_projected_latent: np.ndarray
    predicted_latents: np.ndarray
    future_entropy: np.ndarray
    information_gain: np.ndarray
    future_probabilities: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
        }


class APCLTTTopDownScorer:
    """Predict semantic uncertainty for candidate eye movements.

    Candidate actions **must already use the dataset convention**:

        dx = target_x - (W // 2)
        dy = (H // 2) - target_y

    i.e. +x is right and +y is up, exactly as in ``saccades_dxdy.dat``.
    This class performs no coordinate-system conversion.
    """

    def __init__(
        self,
        model: nn.Module,
        semantic_decoder: nn.Linear,
        device: str | torch.device,
        decoder_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.semantic_decoder = semantic_decoder.to(self.device).eval()
        self.decoder_metadata = dict(decoder_metadata or {})

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.semantic_decoder.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        cy_checkpoint_path: str | Path,
        device: str | torch.device | None = None,
    ) -> "APCLTTTopDownScorer":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        state_dict = load_ap_state_dict(checkpoint_path)
        if "sup_lin.weight" not in state_dict:
            raise KeyError(
                "Cannot infer class count: 'sup_lin.weight' is missing from "
                "the AP-CLTT checkpoint."
            )

        num_classes = int(state_dict["sup_lin.weight"].shape[0])
        model = build_rf_predact_model(num_classes=num_classes)
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device).eval()

        semantic_decoder, decoder_metadata = load_semantic_decoder(
            cy_checkpoint_path,
            device=device,
        )

        if int(semantic_decoder.in_features) != 128:
            raise RuntimeError(
                "C_y input dimension must match the 128-D target projection; "
                f"got {semantic_decoder.in_features}."
            )
        if int(semantic_decoder.out_features) != num_classes:
            raise RuntimeError(
                "AP-CLTT and C_y disagree on the number of classes: "
                f"{num_classes} vs {semantic_decoder.out_features}."
            )

        return cls(
            model=model,
            semantic_decoder=semantic_decoder,
            device=device,
            decoder_metadata=decoder_metadata,
        )

    @staticmethod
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

        tensor = tensor.to(dtype=torch.float32)
        if tensor.numel() and tensor.max() > 1.5:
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

    @staticmethod
    def _prepare_actions(
        candidate_actions_px: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        actions = torch.as_tensor(
            candidate_actions_px,
            dtype=torch.float32,
        )
        if actions.ndim != 2 or actions.shape[1] != 2:
            raise ValueError(
                "candidate_actions_px must have shape [K,2], got "
                f"{tuple(actions.shape)}"
            )
        if actions.shape[0] < 1:
            raise ValueError("At least one candidate action is required")
        if not torch.isfinite(actions).all():
            raise ValueError("candidate_actions_px contains NaN/inf")
        return actions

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
    ) -> APCLTTScoreResult:
        image = self._prepare_observation(observation).to(self.device)
        actions = self._prepare_actions(candidate_actions_px).to(self.device)

        h_current = self.model(image)
        y_current = self.model.target_projection(h_current)

        num_candidates = int(actions.shape[0])
        action_embedding = self.model.action_encoder(actions)
        y_pred = self.model.transition_predictor(
            torch.cat(
                [
                    h_current.expand(num_candidates, -1),
                    action_embedding,
                ],
                dim=1,
            )
        )

        current_logits = self.semantic_decoder(y_current)
        future_logits = self.semantic_decoder(y_pred)

        current_entropy_t = entropy_from_logits(current_logits)[0]
        future_entropy = entropy_from_logits(future_logits)
        information_gain = current_entropy_t - future_entropy

        current_probabilities = torch.softmax(
            current_logits,
            dim=1,
        ).squeeze(0)
        future_probabilities = torch.softmax(
            future_logits,
            dim=1,
        )

        def np32(tensor: torch.Tensor) -> np.ndarray:
            return tensor.detach().cpu().numpy().astype(np.float32)

        return APCLTTScoreResult(
            candidate_actions_px=np.asarray(
                candidate_actions_px,
                dtype=np.float32,
            ),
            current_entropy=float(current_entropy_t.item()),
            current_probabilities=np32(current_probabilities),
            current_projected_latent=np32(y_current.squeeze(0)),
            predicted_latents=np32(y_pred),
            future_entropy=np32(future_entropy),
            information_gain=np32(information_gain),
            future_probabilities=np32(future_probabilities),
        )
