import os

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision.models import resnet18, resnet50
from torchvision import transforms as T

from datasets import DATASETS


IMGNET_MEAN = (0.485, 0.456, 0.406)
IMGNET_STD = (0.229, 0.224, 0.225)

MODELS = {
    "resnet18": resnet18,
    "resnet50": resnet50,
}


def pil_to_rgb(img):
    return img.convert("RGB")


def omegaconf_select(cfg, key, default=None):
    """Wrapper for OmegaConf.select that converts the string 'None' to None."""
    value = OmegaConf.select(
        cfg,
        key,
        default=default,
    )
    if value == "None":
        return None
    return value


def parse_cfg(cfg):
    cfg.seed = omegaconf_select(
        cfg,
        "seed",
        0,
    )
    cfg.dataset.dataloader.num_workers = omegaconf_select(
        cfg.dataset.dataloader,
        "num_workers",
        4,
    )
    cfg.dataset.dataloader.pin_memory = omegaconf_select(
        cfg.dataset.dataloader,
        "pin_memory",
        True,
    )
    return cfg


def get_transform(cfg):
    transform_train = []
    transform_test = []

    if cfg.comb:
        transform_train.append(
            T.RandomResizedCrop(
                size=cfg.crop_size,
                scale=(0.2, 1),
            )
        )
        s = 1
        transform_train.append(
            T.RandomApply(
                [
                    T.ColorJitter(
                        0.8 * s,
                        0.8 * s,
                        0.8 * s,
                        0.2 * s,
                    )
                ],
                p=0.8,
            )
        )
        transform_train.append(
            T.RandomGrayscale(p=0.2)
        )

    if cfg.center_crop:
        if not cfg.comb:
            transform_train.append(
                T.Resize(
                    int(cfg.crop_size * 8 / 7),
                    interpolation=T.InterpolationMode.BICUBIC,
                )
            )
            transform_train.append(
                T.CenterCrop(cfg.crop_size)
            )

        transform_test.append(
            T.Resize(
                int(cfg.crop_size * 8 / 7),
                interpolation=T.InterpolationMode.BICUBIC,
            )
        )
        transform_test.append(
            T.CenterCrop(cfg.crop_size)
        )

    if getattr(cfg, "expand_channels", False):
        transform_train.append(
            T.Lambda(pil_to_rgb)
        )
        transform_test.append(
            T.Lambda(pil_to_rgb)
        )

    transform_train.append(T.ToTensor())
    transform_test.append(T.ToTensor())

    if cfg.imgnet_normalize:
        transform_train.append(
            T.Normalize(
                IMGNET_MEAN,
                IMGNET_STD,
            )
        )
        transform_test.append(
            T.Normalize(
                IMGNET_MEAN,
                IMGNET_STD,
            )
        )

    return (
        T.Compose(transform_train),
        T.Compose(transform_test),
    )


def get_dataset_kwargs(cfg):
    """Build the common kwargs passed to FOVEvent/FOVGrouped.

    ``split_mode`` and ``object_split_file`` are kept at the dataset level in
    YAML because they define the experimental split protocol. Lower-level
    dataset options remain under ``dataset.kwargs``.
    """
    dataset_kwargs = OmegaConf.to_container(
        cfg.kwargs,
        resolve=True,
    )

    dataset_kwargs["split_mode"] = str(
        cfg.split_mode
    )

    dataset_kwargs["object_split_file"] = (
        omegaconf_select(
            cfg,
            "object_split_file",
            None,
        )
    )

    return dataset_kwargs


def get_dataloader(
    cfg,
    transform_train,
    transform_test,
):
    dataset_kwargs = get_dataset_kwargs(cfg)

    dataset_train = DATASETS[cfg.name](
        data_root=cfg.data_root,
        fov_split="train",
        transform=transform_train,
        **dataset_kwargs,
    )

    dataset_test = DATASETS[cfg.name](
        data_root=cfg.data_root,
        fov_split="test",
        transform=transform_test,
        **dataset_kwargs,
    )

    dataloader_train = DataLoader(
        dataset_train,
        shuffle=True,
        drop_last=False,
        **cfg.dataloader,
    )

    dataloader_test = DataLoader(
        dataset_test,
        shuffle=False,
        drop_last=False,
        **cfg.dataloader,
    )

    return (
        dataloader_train,
        dataloader_test,
        dataset_train.n_classes,
    )


def save_model(
    fabric,
    model,
    run_dir,
    epoch,
    optimizer=None,
):
    path = os.path.join(
        run_dir,
        "models",
    )

    if fabric.global_rank == 0:
        os.makedirs(
            path,
            exist_ok=True,
        )

    obj = {
        "model": model,
    }

    if optimizer is not None:
        obj["optimizer"] = optimizer.state_dict()

    fabric.save(
        os.path.join(
            path,
            f"epoch_{epoch}.pt",
        ),
        obj,
    )
