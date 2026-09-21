# -*- coding: utf-8 -*-
"""Frozen AP-CLTT inference for hierarchical active vision.

Two controller variants are exposed:

1. ``APCLTTTopDownScorer``
   Backward-compatible single-model controller used by the original
   implementation. It scores each candidate from the semantic entropy of the
   predicted next-view target latent.

2. ``APCLTTEnsembleTopDownScorer``
   Multi-seed controller used by the revised hierarchical active-vision test.
   Each independently trained AP-CLTT model keeps its own latent space and its
   corresponding semantic decoder. Latents are never averaged across seeds.
   Only class probabilities, which share the same 105-class semantic space,
   are combined.

For the ensemble controller, every real observed foveation contributes semantic
logits to a per-seed running history. Candidate actions are evaluated by
hypothetically adding their predicted next-view semantic logits to that real
history. The selected action is therefore the one with minimum entropy of the
hypothetical accumulated ensemble class distribution.

This is an active-perception belief proxy rather than a formal Bayesian
posterior. The accumulated state is deliberately constructed only from real
observations; predicted latents are used for counterfactual candidate scoring
and are never fed back as the next sensory state.
"""

from __future__ import annotations

from dataclasses import dataclass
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


# =============================================================================
# Checkpoint loading
# =============================================================================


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


def _semantic_decoder_dimensions(decoder: nn.Module) -> tuple[int, int]:
    """Return input/output dimensionality for linear or sequential C_y."""
    linear_layers = [
        module
        for module in decoder.modules()
        if isinstance(module, nn.Linear)
    ]
    if not linear_layers:
        raise TypeError("Semantic decoder contains no nn.Linear layers")
    return (
        int(linear_layers[0].in_features),
        int(linear_layers[-1].out_features),
    )


def load_semantic_decoder(
    decoder_path: str | Path,
    device: str | torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load an Experiment-4 semantic decoder trained on target latents.

    Supported checkpoints
    ---------------------
    Original linear decoder::

        Linear(128, n_classes)

    Revised nonlinear decoder::

        Linear(128, hidden) -> ReLU -> Linear(hidden, n_classes)

    The latter is identified from ``decoder_type='mlp'`` in the checkpoint.
    For robustness, the architecture can also be inferred from state-dict keys
    when the metadata field is absent.
    """
    payload = _torch_load(decoder_path)

    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise TypeError(
            f"Unsupported C_y checkpoint format: {decoder_path}"
        )

    if bool(payload.get("standardized", False)):
        raise ValueError(
            "This controller expects the Experiment-4 non-standardized C_y."
        )

    state_dict = payload["state_dict"]
    if not isinstance(state_dict, dict):
        raise TypeError("C_y 'state_dict' must be a mapping")

    in_features = int(payload["in_features"])
    n_classes = int(payload["n_classes"])

    decoder_type = str(payload.get("decoder_type", "")).strip().lower()
    if not decoder_type:
        keys = set(state_dict.keys())
        if "weight" in keys:
            decoder_type = "linear"
        elif "0.weight" in keys and "2.weight" in keys:
            decoder_type = "mlp"
        else:
            raise ValueError(
                "Could not infer C_y architecture from checkpoint. "
                "Expected a linear state_dict or decoder_type='mlp'."
            )

    if decoder_type == "linear":
        decoder: nn.Module = nn.Linear(in_features, n_classes)

    elif decoder_type == "mlp":
        activation = str(payload.get("activation", "ReLU")).strip().lower()
        if activation != "relu":
            raise ValueError(
                "Only the Experiment-4 ReLU MLP decoder is currently "
                f"supported; got activation={activation!r}."
            )

        hidden_features = payload.get("hidden_features")
        if hidden_features is None:
            try:
                hidden_features = int(state_dict["0.weight"].shape[0])
            except Exception as exc:  # pragma: no cover - defensive path
                raise ValueError(
                    "MLP C_y checkpoint is missing hidden_features and it "
                    "could not be inferred from '0.weight'."
                ) from exc

        hidden_features = int(hidden_features)
        decoder = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, n_classes),
        )

    else:
        raise ValueError(
            f"Unsupported C_y decoder_type={decoder_type!r}. "
            "Expected 'linear' or 'mlp'."
        )

    decoder.load_state_dict(state_dict, strict=True)
    decoder = decoder.to(device).eval()

    for parameter in decoder.parameters():
        parameter.requires_grad_(False)

    metadata = dict(payload)
    metadata["decoder_type"] = decoder_type
    return decoder, metadata


def _build_model_and_decoder(
    checkpoint_path: str | Path,
    cy_checkpoint_path: str | Path,
    device: str | torch.device,
) -> tuple[nn.Module, nn.Module, dict[str, Any], int]:
    """Load one AP-CLTT model and its matching semantic decoder."""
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

    decoder_in, decoder_out = _semantic_decoder_dimensions(semantic_decoder)
    if decoder_in != 128:
        raise RuntimeError(
            "C_y input dimension must match the 128-D target projection; "
            f"got {decoder_in}."
        )
    if decoder_out != num_classes:
        raise RuntimeError(
            "AP-CLTT and C_y disagree on the number of classes: "
            f"{num_classes} vs {decoder_out}."
        )

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model, semantic_decoder, decoder_metadata, num_classes


# =============================================================================
# Probability helpers
# =============================================================================


def entropy_from_probabilities(probabilities: torch.Tensor) -> torch.Tensor:
    """Categorical Shannon entropy in nats along the final dimension."""
    probabilities = probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny)
    return -(probabilities * probabilities.log()).sum(dim=-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Categorical Shannon entropy in nats for each row of logits."""
    log_probabilities = F.log_softmax(logits, dim=-1)
    probabilities = log_probabilities.exp()
    return -(probabilities * log_probabilities).sum(dim=-1)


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


# =============================================================================
# Backward-compatible single-model controller
# =============================================================================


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
    """Original single-model next-view semantic-entropy controller.

    Candidate actions **must already use the dataset convention**::

        dx = target_x - (W // 2)
        dy = (H // 2) - target_y

    i.e. +x is right and +y is up, exactly as in ``saccades_dxdy.dat``.
    This class performs no coordinate-system conversion.
    """

    def __init__(
        self,
        model: nn.Module,
        semantic_decoder: nn.Module,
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

        model, decoder, metadata, _ = _build_model_and_decoder(
            checkpoint_path,
            cy_checkpoint_path,
            device=device,
        )
        return cls(
            model=model,
            semantic_decoder=decoder,
            device=device,
            decoder_metadata=metadata,
        )

    # Preserve the old notebook-facing API.
    _prepare_observation = staticmethod(_prepare_observation)
    _prepare_actions = staticmethod(_prepare_actions)

    @torch.inference_mode()
    def encode_target_latent(
        self,
        observation: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        image = _prepare_observation(observation).to(self.device)
        return self.model.target_projection(self.model(image))

    @torch.inference_mode()
    def score_candidates(
        self,
        observation: np.ndarray | torch.Tensor,
        candidate_actions_px: np.ndarray | torch.Tensor,
    ) -> APCLTTScoreResult:
        image = _prepare_observation(observation).to(self.device)
        actions = _prepare_actions(candidate_actions_px).to(self.device)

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

        return APCLTTScoreResult(
            candidate_actions_px=np.asarray(
                candidate_actions_px,
                dtype=np.float32,
            ),
            current_entropy=float(current_entropy_t.item()),
            current_probabilities=_np32(current_probabilities),
            current_projected_latent=_np32(y_current.squeeze(0)),
            predicted_latents=_np32(y_pred),
            future_entropy=_np32(future_entropy),
            information_gain=_np32(information_gain),
            future_probabilities=_np32(future_probabilities),
        )


# =============================================================================
# Revised multi-seed accumulated-belief controller
# =============================================================================


@dataclass
class APCLTTEnsembleScoreResult:
    """Semantic state and candidate scores for the ensemble controller."""

    candidate_actions_px: np.ndarray
    observed_foveations: int

    # Accumulated class belief after incorporating the current *real* view.
    current_entropy: float
    current_probabilities: np.ndarray
    current_seed_probabilities: np.ndarray
    current_seed_disagreement: float

    # Latents are retained only for diagnostics and are never averaged across
    # seeds. Shapes: [S,D] and [S,K,D].
    current_projected_latents: np.ndarray
    predicted_latents: np.ndarray

    # Candidate hypothetical accumulated beliefs.
    future_entropy: np.ndarray
    information_gain: np.ndarray
    future_probabilities: np.ndarray
    future_seed_probabilities: np.ndarray
    future_seed_disagreement: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
        }


class APCLTTEnsembleTopDownScorer:
    """Three-seed AP-CLTT controller with accumulated semantic evidence.

    The class supports any number of independently trained seeds >= 1, although
    the intended experiment uses seeds 0, 1 and 2.

    Real observations update a per-seed running sum of semantic logits. For
    seed ``s`` and decision time ``t``::

        L_t,s = sum_{tau=1..t} C_y,s(y_tau,s)
        b_t,s = softmax(L_t,s / t)

    A candidate action ``k`` produces predicted next-view logits
    ``lhat_(t+1,s,k)``. Its hypothetical per-seed belief is::

        btilde_(t+1,s,k) = softmax((L_t,s + lhat_(t+1,s,k)) / (t+1))

    Per-seed probabilities are averaged in the shared semantic class space::

        btilde_(t+1,k) = mean_s btilde_(t+1,s,k)

    The caller selects the candidate with minimum entropy of this ensemble
    hypothetical belief. ``information_gain`` is logged as
    ``H(b_t) - H(btilde_(t+1,k))`` but is not required for the argmin rule.
    """

    def __init__(
        self,
        models: Sequence[nn.Module],
        semantic_decoders: Sequence[nn.Module],
        device: str | torch.device,
        decoder_metadata: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        if len(models) < 1:
            raise ValueError("At least one AP-CLTT model is required")
        if len(models) != len(semantic_decoders):
            raise ValueError(
                "models and semantic_decoders must have the same length"
            )

        self.device = torch.device(device)
        self.models = [model.to(self.device).eval() for model in models]
        self.semantic_decoders = [
            decoder.to(self.device).eval()
            for decoder in semantic_decoders
        ]
        self.decoder_metadata = [
            dict(metadata)
            for metadata in (decoder_metadata or [{} for _ in models])
        ]

        if len(self.decoder_metadata) != len(self.models):
            raise ValueError(
                "decoder_metadata must be absent or match the model count"
            )

        for model in self.models:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        for decoder in self.semantic_decoders:
            for parameter in decoder.parameters():
                parameter.requires_grad_(False)

        class_counts = {
            _semantic_decoder_dimensions(decoder)[1]
            for decoder in self.semantic_decoders
        }
        if len(class_counts) != 1:
            raise RuntimeError(
                "All semantic decoders must use the same class space"
            )

        self.num_models = len(self.models)
        self.num_classes = int(next(iter(class_counts)))
        self.reset_history()

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_paths: Sequence[str | Path],
        cy_checkpoint_paths: Sequence[str | Path],
        device: str | torch.device | None = None,
    ) -> "APCLTTEnsembleTopDownScorer":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint_paths = list(checkpoint_paths)
        cy_checkpoint_paths = list(cy_checkpoint_paths)

        if len(checkpoint_paths) < 1:
            raise ValueError("checkpoint_paths must contain at least one model")
        if len(checkpoint_paths) != len(cy_checkpoint_paths):
            raise ValueError(
                "checkpoint_paths and cy_checkpoint_paths must have equal "
                "length"
            )

        models: list[nn.Module] = []
        decoders: list[nn.Module] = []
        metadata: list[dict[str, Any]] = []
        class_counts: list[int] = []

        for ap_path, cy_path in zip(
            checkpoint_paths,
            cy_checkpoint_paths,
            strict=True,
        ):
            model, decoder, decoder_metadata, num_classes = (
                _build_model_and_decoder(
                    ap_path,
                    cy_path,
                    device=device,
                )
            )
            models.append(model)
            decoders.append(decoder)
            metadata.append(decoder_metadata)
            class_counts.append(num_classes)

        if len(set(class_counts)) != 1:
            raise RuntimeError(
                "All AP-CLTT seeds must use the same semantic class count; "
                f"got {class_counts}."
            )

        # Decoder metadata should also describe the same class order/protocol.
        protocols = {
            str(item.get("protocol"))
            for item in metadata
            if item.get("protocol") is not None
        }
        if len(protocols) > 1:
            raise RuntimeError(
                "C_y checkpoints use different evaluation protocols: "
                f"{sorted(protocols)}"
            )

        return cls(
            models=models,
            semantic_decoders=decoders,
            device=device,
            decoder_metadata=metadata,
        )

    # Same preparation helpers as the single-model controller.
    _prepare_observation = staticmethod(_prepare_observation)
    _prepare_actions = staticmethod(_prepare_actions)

    @property
    def observed_foveations(self) -> int:
        return int(self._observed_foveations)

    @property
    def model_seed_labels(self) -> list[int | str]:
        labels: list[int | str] = []
        for index, metadata in enumerate(self.decoder_metadata):
            seed = metadata.get("ssl_seed")
            labels.append(int(seed) if seed is not None else index)
        return labels

    def reset_history(self) -> None:
        """Clear accumulated real-observation evidence for a new object."""
        self._logit_sum: torch.Tensor | None = None
        self._observed_foveations = 0

    @torch.inference_mode()
    def score_candidates(
        self,
        observation: np.ndarray | torch.Tensor,
        candidate_actions_px: np.ndarray | torch.Tensor,
    ) -> APCLTTEnsembleScoreResult:
        """Incorporate the current real view and score K candidate saccades.

        This method must be called exactly once per real fixation decision.
        Each call appends ``observation`` to the running semantic history.
        """
        image = _prepare_observation(observation).to(self.device)
        actions = _prepare_actions(candidate_actions_px).to(self.device)
        num_candidates = int(actions.shape[0])

        current_logits_by_seed: list[torch.Tensor] = []
        future_logits_by_seed: list[torch.Tensor] = []
        current_y_by_seed: list[torch.Tensor] = []
        predicted_y_by_seed: list[torch.Tensor] = []

        for model, decoder in zip(
            self.models,
            self.semantic_decoders,
            strict=True,
        ):
            h_current = model(image)
            y_current = model.target_projection(h_current)

            action_embedding = model.action_encoder(actions)
            y_pred = model.transition_predictor(
                torch.cat(
                    [
                        h_current.expand(num_candidates, -1),
                        action_embedding,
                    ],
                    dim=1,
                )
            )

            current_logits = decoder(y_current).squeeze(0)
            future_logits = decoder(y_pred)

            current_logits_by_seed.append(current_logits)
            future_logits_by_seed.append(future_logits)
            current_y_by_seed.append(y_current.squeeze(0))
            predicted_y_by_seed.append(y_pred)

        # [S,C], [S,K,C], [S,D], [S,K,D]
        current_logits_seed = torch.stack(current_logits_by_seed, dim=0)
        future_logits_seed = torch.stack(future_logits_by_seed, dim=0)
        current_y_seed = torch.stack(current_y_by_seed, dim=0)
        predicted_y_seed = torch.stack(predicted_y_by_seed, dim=0)

        # ------------------------------------------------------------------
        # Update state using ONLY the current real observation.
        # ------------------------------------------------------------------
        if self._logit_sum is None:
            self._logit_sum = torch.zeros_like(current_logits_seed)

        self._logit_sum = self._logit_sum + current_logits_seed
        self._observed_foveations += 1
        t = int(self._observed_foveations)

        # Per-seed accumulated current semantic distributions [S,C].
        current_mean_logits_seed = self._logit_sum / float(t)
        current_seed_probabilities = torch.softmax(
            current_mean_logits_seed,
            dim=-1,
        )

        # Ensemble is performed only in the shared class-probability space.
        current_probabilities = current_seed_probabilities.mean(dim=0)
        current_entropy_t = entropy_from_probabilities(
            current_probabilities.unsqueeze(0)
        )[0]

        current_seed_entropy = entropy_from_probabilities(
            current_seed_probabilities
        )
        current_seed_disagreement = (
            current_entropy_t - current_seed_entropy.mean()
        ).clamp_min(0.0)

        # ------------------------------------------------------------------
        # Counterfactual candidate beliefs at t+1.
        # No predicted candidate is committed to history.
        # ------------------------------------------------------------------
        hypothetical_mean_logits_seed = (
            self._logit_sum[:, None, :] + future_logits_seed
        ) / float(t + 1)

        # [S,K,C]
        future_seed_probabilities = torch.softmax(
            hypothetical_mean_logits_seed,
            dim=-1,
        )

        # [K,C]
        future_probabilities = future_seed_probabilities.mean(dim=0)
        future_entropy = entropy_from_probabilities(future_probabilities)
        information_gain = current_entropy_t - future_entropy

        # Generalised Jensen-Shannon disagreement across seeds for each K.
        # JSD = H(mean p_s) - mean_s H(p_s)
        future_seed_entropy = entropy_from_probabilities(
            future_seed_probabilities
        )  # [S,K]
        future_seed_disagreement = (
            future_entropy - future_seed_entropy.mean(dim=0)
        ).clamp_min(0.0)

        return APCLTTEnsembleScoreResult(
            candidate_actions_px=np.asarray(
                candidate_actions_px,
                dtype=np.float32,
            ),
            observed_foveations=t,
            current_entropy=float(current_entropy_t.item()),
            current_probabilities=_np32(current_probabilities),
            current_seed_probabilities=_np32(current_seed_probabilities),
            current_seed_disagreement=float(
                current_seed_disagreement.item()
            ),
            current_projected_latents=_np32(current_y_seed),
            predicted_latents=_np32(predicted_y_seed),
            future_entropy=_np32(future_entropy),
            information_gain=_np32(information_gain),
            future_probabilities=_np32(future_probabilities),
            future_seed_probabilities=_np32(future_seed_probabilities),
            future_seed_disagreement=_np32(future_seed_disagreement),
        )
