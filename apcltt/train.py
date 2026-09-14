# -*- coding: utf-8 -*-

import os
from pathlib import Path

import hydra
import lightning as L
import torch
import wandb

from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.fov_grouped import FOVGrouped
from methods import MODULES
from misc import (
    MODELS,
    get_dataloader,
    get_dataset_kwargs,
    get_transform,
    parse_cfg,
    save_model,
)


# ============================================================
# Metric names
# ============================================================

TRAIN_METRIC_KEYS = (
    "train_loss",
    "train_acc",
    "ssl_loss",
    "action_loss",
    "action_acc",
)

TEST_METRIC_KEYS = (
    "test_acc",
    "test_sameobj_retrieval_acc",
)


# ============================================================
# Split protocol names used for local results and W&B grouping
# ============================================================

SPLIT_MODE_TO_PROTOCOL = {
    "objects": "inter_object",
    "foveations": "intra_object",
}


# ============================================================
# Training metrics
# ============================================================

@torch.no_grad()
def get_train_metrics(model, modules):
    """
    Collect the five training metrics accumulated during the epoch.

    Logged training metrics:

        train_loss
            Supervised online-classifier training loss.

        train_acc
            Supervised online-classifier training accuracy.

        ssl_loss
            SimCLR contrastive loss.

        action_loss
            Action-conditioned future-latent InfoNCE loss. In the
            current ActionPredictiveSSL implementation this is the
            weighted contribution of the action objective.

        action_acc
            Future-latent top-1 retrieval accuracy computed over the
            current training batch candidate set.

    Calling each module's eval() method returns its accumulated
    epoch-level metrics and resets its internal accumulators.

    The action metrics are retained for every configuration. Therefore,
    a SimCLR-only run with action-predictive weight 0 still logs
    action_loss=0 and its diagnostic action_acc.
    """

    results = {}

    for module in modules:
        module_results = module.eval(
            model,
            f_l_test=None,
        )

        results.update(
            module_results
        )

    # --------------------------------------------------------
    # Backward compatibility with older metric names
    # --------------------------------------------------------

    if "lin_loss" in results:
        results["train_loss"] = results.pop(
            "lin_loss"
        )

    if "lin_acc" in results:
        results["train_acc"] = results.pop(
            "lin_acc"
        )

    if "act_pred_loss" in results:
        results["action_loss"] = results.pop(
            "act_pred_loss"
        )

    if "act_pred_acc" in results:
        results["action_acc"] = results.pop(
            "act_pred_acc"
        )

    # --------------------------------------------------------
    # Enforce the requested training-metric interface
    # --------------------------------------------------------

    missing = [
        key
        for key in TRAIN_METRIC_KEYS
        if key not in results
    ]

    if missing:
        raise KeyError(
            "Missing required training metrics: "
            f"{missing}. Available metrics: {sorted(results.keys())}"
        )

    return {
        key: results[key]
        for key in TRAIN_METRIC_KEYS
    }


# ============================================================
# Classification test evaluation
# ============================================================

@torch.no_grad()
def eval_classification(
    fabric,
    model,
    dataloader_test,
):
    """
    Evaluate held-out object-classification accuracy.

    The backbone extracts one representation for each held-out
    foveation and the online linear classifier model.sup_lin predicts
    its object category.

    Returns:
        dict:
            test_acc
                Held-out object-classification accuracy.
    """

    model.eval()

    features = []
    labels = []

    for data in tqdm(
        dataloader_test,
        desc="Classification test",
    ):

        images = data[0]
        targets = data[1]

        features.append(
            model(images)
        )

        labels.append(
            targets
        )

    features = torch.cat(
        features,
        dim=0,
    )

    labels = torch.cat(
        labels,
        dim=0,
    )

    # --------------------------------------------------------
    # Gather representations across devices
    # --------------------------------------------------------

    features, labels = fabric.all_gather(
        (
            features,
            labels,
        )
    )

    # Multi-device:
    #     [world_size, N, D] -> [world_size * N, D]
    #
    # Single-device:
    #     [N, D]
    if features.ndim == 3:
        features = features.flatten(
            0,
            1,
        )

    labels = labels.reshape(
        -1
    )

    # --------------------------------------------------------
    # Online linear classifier
    # --------------------------------------------------------

    logits = model.sup_lin(
        features
    )

    predictions = logits.argmax(
        dim=-1
    )

    test_acc = (
        predictions
        == labels
    ).float().mean().item()

    return {
        "test_acc": test_acc,
    }


# ============================================================
# Same-object hard-negative future retrieval
# ============================================================

@torch.no_grad()
def eval_sameobj_retrieval(
    fabric,
    model,
    dataloader_sameobj_test,
):
    """
    Evaluate same-object hard-negative future-latent retrieval.

    Each evaluation sample contains the complete evaluation sequence
    available for one object under the configured split protocol.

    For every held-out transition t -> t+1, the model computes:

        h_t        = backbone(image_t)
        e_a        = action_encoder(action_t)
        prediction = transition_predictor([h_t, e_a])

    The prediction must retrieve the projected representation of the
    true next foveation h_{t+1} among hard negatives from the SAME
    object.

    The current state h_t is excluded from the candidate set. The
    candidate-set size therefore depends on ``n_test_frames``; chance
    top-1 accuracy is 1 / (n_test_frames - 1).

    Importantly, this evaluation always uses the TRUE held-out action.
    No action shuffling is performed here. Shuffled-action inference is
    reserved for separate post-hoc mechanistic analyses.

    Returns:
        dict:
            test_sameobj_retrieval_acc
                Held-out same-object future-latent top-1 retrieval
                accuracy.
    """

    model.eval()

    local_correct = 0
    local_total = 0

    for data in tqdm(
        dataloader_sameobj_test,
        desc="Same-object retrieval test",
    ):

        # ----------------------------------------------------
        # Expected batch structure:
        #
        # ((imgs, actions), label, id_obj)
        #
        # imgs:
        #     [B, N, C, H, W]
        #
        # actions:
        #     [B, N-1, 2]
        # ----------------------------------------------------

        (imgs, actions), _, _ = data

        actions = actions.float()

        batch_size, n_frames, channels, height, width = (
            imgs.shape
        )

        n_transitions = (
            n_frames - 1
        )

        if n_transitions < 1:
            raise RuntimeError(
                "Same-object retrieval requires at least two frames "
                "per grouped sample."
            )

        if actions.shape[1] != n_transitions:
            raise RuntimeError(
                "Grouped actions are not aligned with grouped frames: "
                f"got {actions.shape[1]} actions for {n_frames} frames."
            )

        # ----------------------------------------------------
        # Backbone representations for every held-out foveation
        # ----------------------------------------------------

        features = model(
            imgs.reshape(
                batch_size * n_frames,
                channels,
                height,
                width,
            )
        )

        features = features.reshape(
            batch_size,
            n_frames,
            -1,
        )

        # ----------------------------------------------------
        # Project every foveation into the target latent space
        # ----------------------------------------------------

        targets = model.target_projection(
            features.reshape(
                batch_size * n_frames,
                -1,
            )
        )

        targets = targets.reshape(
            batch_size,
            n_frames,
            -1,
        )

        # ----------------------------------------------------
        # Predict the next latent for all N-1 transitions
        # ----------------------------------------------------

        action_embeddings = model.action_encoder(
            actions.reshape(
                batch_size * n_transitions,
                -1,
            )
        )

        action_embeddings = action_embeddings.reshape(
            batch_size,
            n_transitions,
            -1,
        )

        predictor_inputs = torch.cat(
            [
                features[:, :n_transitions],
                action_embeddings,
            ],
            dim=-1,
        )

        predictions = model.transition_predictor(
            predictor_inputs.reshape(
                batch_size * n_transitions,
                -1,
            )
        )

        predictions = predictions.reshape(
            batch_size,
            n_transitions,
            -1,
        )

        # ----------------------------------------------------
        # Cosine-similarity retrieval within each object only
        # ----------------------------------------------------

        predictions = F.normalize(
            predictions,
            dim=-1,
        )

        targets = F.normalize(
            targets,
            dim=-1,
        )

        # logits[b, t, k] compares prediction for transition t
        # against candidate frame k of the same object b.
        logits = torch.einsum(
            "btd,bnd->btn",
            predictions,
            targets,
        )

        transition_idx = torch.arange(
            n_transitions,
            device=logits.device,
        )

        # ----------------------------------------------------
        # Exclude the current state h_t from the candidate set.
        #
        # Correct target for transition t is frame t+1.
        # ----------------------------------------------------

        logits[
            :,
            transition_idx,
            transition_idx,
        ] = -torch.inf

        retrieval_targets = (
            transition_idx + 1
        )

        retrieved_frames = logits.argmax(
            dim=-1
        )

        correct = (
            retrieved_frames
            == retrieval_targets.unsqueeze(0)
        ).sum().item()

        local_correct += correct
        local_total += (
            batch_size
            * n_transitions
        )

    if local_total == 0:
        raise RuntimeError(
            "Same-object retrieval test produced zero transitions. "
            "Check the grouped test dataset."
        )

    # --------------------------------------------------------
    # Aggregate counts across devices.
    #
    # Candidate sets remain strictly within each object. Only the
    # final correct/total counts are gathered across devices.
    # --------------------------------------------------------

    device = next(
        model.parameters()
    ).device

    stats = torch.tensor(
        [
            local_correct,
            local_total,
        ],
        dtype=torch.long,
        device=device,
    )

    stats = fabric.all_gather(
        stats
    )

    stats = stats.reshape(
        -1,
        2,
    ).sum(
        dim=0
    )

    total_correct = stats[0].item()
    total_samples = stats[1].item()

    return {
        "test_sameobj_retrieval_acc": (
            total_correct
            / total_samples
        ),
    }


# ============================================================
# Training
# ============================================================

@hydra.main(
    version_base=None
)
def train(cfg):
    """
    Train the configured representation-learning model.

    The training procedure combines the modules listed in
    cfg.model.modules. For the FOVEA action-predictive setup these
    typically include:

        SSL
            SimCLR representation-learning objective.

        ActionPredictiveSSL
            Action-conditioned future-latent prediction objective.

        OnlineLinearEval
            Online supervised linear probe used to monitor the
            discriminative quality of the learned representations.

    Logged metrics
    --------------

    Every epoch:

        train_loss
        train_acc
        ssl_loss
        action_loss
        action_acc

    Held-out evaluation is performed:

        - after epoch 1;
        - every cfg.test_every epochs thereafter.

    Held-out metrics:

        test_acc
        test_sameobj_retrieval_acc

    Therefore, with:

        cfg.test_every = 10
        cfg.num_epochs = 100

    held-out evaluation occurs at:

        1, 10, 20, 30, ..., 100

    The same-object retrieval metric uses true held-out actions only.
    Shuffled-action inference is intentionally not part of periodic
    training evaluation and should be performed separately as a
    post-hoc mechanistic analysis.

    Model checkpoints are saved every cfg.save_every epochs.

    Epoch numbering is one-based:

        1, 2, ..., cfg.num_epochs

    No artificial epoch-0 metrics are logged.

    Local output directories are organized as:

        results/<protocol>/<experiment>/<run_name>/

    where ``protocol`` is derived from ``dataset.split_mode``:

        objects     -> inter_object
        foveations  -> intra_object

    W&B local files are stored once per experiment under:

        results/<protocol>/<experiment>/wandb/
    """

    # --------------------------------------------------------
    # Parse configuration
    # --------------------------------------------------------

    OmegaConf.set_struct(
        cfg,
        False,
    )

    cfg = parse_cfg(
        cfg
    )

    # --------------------------------------------------------
    # Lightning Fabric
    # --------------------------------------------------------

    fabric = L.Fabric(
        **cfg.fabric
    )

    fabric.seed_everything(
        cfg.seed
    )

    fabric.launch()

    # ========================================================
    # Experiment and run directories
    # ========================================================

    split_mode = str(
        cfg.dataset.split_mode
    ).lower()

    if split_mode not in SPLIT_MODE_TO_PROTOCOL:
        raise ValueError(
            "dataset.split_mode must be 'objects' or 'foveations', "
            f"got {split_mode!r}."
        )

    protocol = SPLIT_MODE_TO_PROTOCOL[split_mode]
    experiment = str(cfg.experiment)
    run_name = str(cfg.wandb.name)

    # Resolve relative result paths from the repository root rather than
    # from Hydra's current working directory.
    repo_root = Path(__file__).resolve().parent
    results_root = Path(str(cfg.results_dir))
    if not results_root.is_absolute():
        results_root = repo_root / results_root

    experiment_dir = (
        results_root
        / protocol
        / experiment
    )
    run_dir = experiment_dir / run_name

    if fabric.global_rank == 0:
        experiment_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Store the fully resolved configuration next to the checkpoints.
        # This makes each local run self-describing even without W&B.
        (run_dir / "config.yaml").write_text(
            OmegaConf.to_yaml(
                cfg,
                resolve=True,
            ),
            encoding="utf-8",
        )

    fabric.barrier()

    # --------------------------------------------------------
    # Weights & Biases
    # --------------------------------------------------------

    # Group names encode both the evaluation protocol and experiment.
    # Example: inter_object_experiment_1
    wandb_group = f"{protocol}_{experiment}"

    if fabric.global_rank == 0:
        wandb_kwargs = OmegaConf.to_container(
            cfg.wandb,
            resolve=True,
        )

        # The group is derived here so filesystem and W&B cannot diverge.
        wandb_kwargs["group"] = wandb_group

        tags = list(
            wandb_kwargs.get("tags", [])
            or []
        )
        for tag in (
            protocol,
            experiment,
            split_mode,
        ):
            if tag not in tags:
                tags.append(tag)
        wandb_kwargs["tags"] = tags

        wandb_config = OmegaConf.to_container(
            cfg,
            resolve=True,
        )
        wandb_config["protocol"] = protocol
        wandb_config["experiment"] = experiment
        wandb_config["run_dir"] = str(run_dir)

        wandb.init(
            resume=None,
            dir=str(experiment_dir),
            config=wandb_config,
            **wandb_kwargs,
        )

    # --------------------------------------------------------
    # Dataset transforms
    # --------------------------------------------------------

    transform_train, transform_test = (
        get_transform(
            cfg.transforms
        )
    )

    # --------------------------------------------------------
    # Standard training and classification-test dataloaders
    # --------------------------------------------------------

    (
        dataloader_train,
        dataloader_test,
        n_classes,
    ) = get_dataloader(
        cfg.dataset,
        transform_train,
        transform_test,
    )

    # --------------------------------------------------------
    # Verify that the action-predictive module is available.
    #
    # The module remains present for the SimCLR-only baseline,
    # where its training weight can be set to zero. Its heads are
    # still required to compute the diagnostic action metrics and
    # same-object retrieval evaluation.
    # --------------------------------------------------------

    action_predictive_cfg = next(
        (
            module_cfg
            for module_cfg
            in cfg.model.modules
            if module_cfg.name
            == "action_predictive"
        ),
        None,
    )

    if action_predictive_cfg is None:

        raise ValueError(
            "This training configuration requires an "
            "'action_predictive' module in cfg.model.modules."
        )

    # --------------------------------------------------------
    # Same-object hard-negative retrieval dataset
    #
    # One grouped sample contains the complete test sequence for one
    # object under the selected protocol. In objects mode this may be
    # all 126 foveations of an unseen object; in foveations mode it is
    # the held-out temporal block. The current state is excluded from
    # retrieval candidates, so chance is 1 / (n_test_frames - 1).
    #
    # Cross-object batch composition is irrelevant because retrieval
    # candidates are constructed independently within each object.
    # Therefore no random Subset/permutation is needed.
    # --------------------------------------------------------

    dataset_kwargs = get_dataset_kwargs(
        cfg.dataset
    )

    n_test_frames = int(
        dataset_kwargs[
            "n_test_frames"
        ]
    )

    dataset_sameobj_test = FOVGrouped(
        data_root=cfg.dataset.data_root,
        fov_split="test",
        transform=transform_test,
        group_n=n_test_frames,
        group_mode="first",
        group_stride=1,
        include_actions=True,
        **dataset_kwargs,
    )

    # Keep the approximate number of images processed per evaluation
    # batch close to the standard dataloader batch size. For example,
    # a normal batch size of 256 and 25 frames/object gives 10 grouped
    # objects per batch -> 250 images.
    sameobj_batch_size = max(
        1,
        int(
            cfg.dataset
            .dataloader
            .batch_size
        )
        // n_test_frames,
    )

    dataloader_sameobj_test = DataLoader(
        dataset_sameobj_test,
        batch_size=sameobj_batch_size,
        shuffle=False,
        num_workers=(
            cfg.dataset
            .dataloader
            .num_workers
        ),
        pin_memory=(
            cfg.dataset
            .dataloader
            .pin_memory
        ),
        drop_last=False,
    )

    # --------------------------------------------------------
    # Backbone
    # --------------------------------------------------------

    model = MODELS[
        cfg.model.name
    ]()

    # Remove the original classifier and use the network as a
    # representation-learning backbone.
    model.fc = nn.Identity()

    # --------------------------------------------------------
    # Auxiliary learning/evaluation modules
    # --------------------------------------------------------

    modules = []

    for module_cfg in cfg.model.modules:

        module_cfg.num_input = (
            cfg.model.num_output
        )

        modules.append(
            MODULES[
                module_cfg.name
            ](
                module_cfg,
                model,
                fabric,
                n_classes,
            )
        )

    # --------------------------------------------------------
    # Synchronized Batch Normalization
    # --------------------------------------------------------

    model = (
        torch.nn.SyncBatchNorm
        .convert_sync_batchnorm(
            model
        )
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.optimizer.lr,
        weight_decay=(
            cfg.optimizer.weight_decay
        ),
    )

    # --------------------------------------------------------
    # Fabric setup
    # --------------------------------------------------------

    model, optimizer = fabric.setup(
        model,
        optimizer,
    )

    (
        dataloader_train,
        dataloader_test,
        dataloader_sameobj_test,
    ) = fabric.setup_dataloaders(
        dataloader_train,
        dataloader_test,
        dataloader_sameobj_test,
        move_to_device=True,
    )

    # ========================================================
    # Training loop
    # ========================================================

    for epoch in range(
        1,
        cfg.num_epochs + 1,
    ):

        model.train()

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        for data in tqdm(
            dataloader_train,
            desc=f"Train epoch {epoch}",
        ):

            outputs = [
                model(
                    data[0][0]
                ),
                model(
                    data[0][1]
                ),
            ]

            total_loss = 0.0

            for module in modules:

                total_loss = (
                    total_loss
                    + module(
                        model,
                        outputs,
                        data[0][-1],
                        data[1],
                    )
                )

            optimizer.zero_grad()

            fabric.backward(
                total_loss
            )

            optimizer.step()

        # ----------------------------------------------------
        # Training metrics
        # ----------------------------------------------------

        logs = {
            "epoch": epoch,
        }

        logs.update(
            get_train_metrics(
                model,
                modules,
            )
        )

        # ----------------------------------------------------
        # Held-out evaluation schedule
        # ----------------------------------------------------

        run_test = (
            epoch == 1
            or epoch
            % cfg.test_every
            == 0
        )

        if run_test:

            # -----------------------------------------------
            # Held-out object classification
            # -----------------------------------------------

            logs.update(
                eval_classification(
                    fabric=fabric,
                    model=model,
                    dataloader_test=(
                        dataloader_test
                    ),
                )
            )

            # -----------------------------------------------
            # Held-out same-object hard-negative retrieval
            #
            # Always uses the true held-out action.
            # -----------------------------------------------

            logs.update(
                eval_sameobj_retrieval(
                    fabric=fabric,
                    model=model,
                    dataloader_sameobj_test=(
                        dataloader_sameobj_test
                    ),
                )
            )

        # ----------------------------------------------------
        # Enforce the requested metric interface before logging.
        #
        # On non-test epochs only the five training metrics are
        # present. On test epochs the two held-out metrics are added.
        # ----------------------------------------------------

        required_keys = list(
            TRAIN_METRIC_KEYS
        )

        if run_test:
            required_keys.extend(
                TEST_METRIC_KEYS
            )

        missing = [
            key
            for key in required_keys
            if key not in logs
        ]

        if missing:
            raise KeyError(
                "Missing required logged metrics: "
                f"{missing}."
            )

        allowed_keys = {
            "epoch",
            *required_keys,
        }

        logs = {
            key: value
            for key, value in logs.items()
            if key in allowed_keys
        }

        # ----------------------------------------------------
        # W&B logging
        # ----------------------------------------------------

        if fabric.global_rank == 0:

            wandb.log(
                logs
            )

        # ----------------------------------------------------
        # Checkpointing
        # ----------------------------------------------------

        if (
            cfg.save_model
            and epoch
            % cfg.save_every
            == 0
        ):

            save_model(
                fabric,
                model,
                str(run_dir),
                epoch,
                optimizer,
            )

            fabric.barrier()

    # --------------------------------------------------------
    # Finish W&B run
    # --------------------------------------------------------

    if fabric.global_rank == 0:

        wandb.finish()


if __name__ == "__main__":

    train()
