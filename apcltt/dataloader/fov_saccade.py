# -*- coding: utf-8 -*-

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class FOVEvent(Dataset):
    """FOVEA event/RGB dataset with object- or foveation-level splitting.

    Parameters
    ----------
    fov_split : {"train", "test"}
        Which side of the selected protocol to instantiate.

    split_mode : {"objects", "foveations"}
        ``objects``
            Train and test contain disjoint object identities according to
            ``object_split_file``. Train uses the first ``n_train_frames``
            foveations of each training object, while test uses the last
            ``n_test_frames`` foveations of each unseen test object.

        ``foveations``
            Train and test use the same retained objects but disjoint temporal
            regions. Train uses the first ``n_train_frames`` foveations and
            test uses the last ``n_test_frames`` foveations. Consequently,
            ``n_train_frames + n_test_frames <= n_total_frames`` is required.
    """

    VALID_FOV_SPLITS = {"train", "test"}
    VALID_SPLIT_MODES = {"objects", "foveations"}

    def __init__(
        self,
        data_root,
        fov_split,
        transform,
        split_mode="foveations",
        object_split_file=None,
        time_range=1,
        mode="ROI_event_foveation",
        n_total_frames=126,
        n_train_frames=101,
        n_test_frames=25,
        cache_per_object=True,
        max_train_pairs_per_object=None,
    ):
        self.data_root = str(data_root)
        self.transform = transform
        self.time_range = time_range
        self.fov_split = str(fov_split).lower().strip()
        self.split_mode = str(split_mode).lower().strip()
        self.object_split_file = object_split_file
        self.mode = mode

        # -------------------------------------------------------
        # Configurable dataset parameters
        # -------------------------------------------------------

        self.n_total_frames = int(n_total_frames)
        self.n_train_frames = int(n_train_frames)
        self.n_test_frames = int(n_test_frames)
        self.cache_per_object = bool(cache_per_object)

        if max_train_pairs_per_object is None:
            self.max_train_pairs_per_object = None
        else:
            self.max_train_pairs_per_object = int(
                max_train_pairs_per_object
            )
            if self.max_train_pairs_per_object < 1:
                raise ValueError(
                    "max_train_pairs_per_object must be >= 1 or None"
                )

        self._validate_split_configuration()

        # -------------------------------------------------------
        # Temporal regions
        # -------------------------------------------------------
        # Train always starts at frame 0.
        #
        # objects:
        #   train objects -> first n_train_frames
        #   test objects  -> last n_test_frames
        #
        # foveations:
        #   same objects
        #   train -> first n_train_frames
        #   test  -> last n_test_frames
        # -------------------------------------------------------

        self.train_start_frame = 0

        # Test always uses the tail of the trajectory.
        self.test_start_frame = (self.n_total_frames - self.n_test_frames)

        # -------------------------------------------------------
        # Metadata
        # -------------------------------------------------------

        metadata_path = os.path.join(
            self.data_root,
            "metadata.csv",
        )

        dataset_all = pd.read_csv(metadata_path)

        if "status" in dataset_all.columns:
            dataset_all = dataset_all[
                dataset_all["status"]
                .astype(str)
                .str.lower()
                == "ok"
            ].reset_index(drop=True)

        required_metadata = {
            "object_category",
            "object_id",
            "view_id",
        }

        missing_metadata = (
            required_metadata - set(dataset_all.columns)
        )

        if missing_metadata:
            raise ValueError(
                "metadata.csv is missing columns: "
                f"{sorted(missing_metadata)}"
            )

        # Normalise identifiers once so comparisons with object_split.csv
        # are deterministic.
        dataset_all = dataset_all.copy()
        dataset_all["object_id"] = (
            dataset_all["object_id"]
            .astype(str)
            .str.strip()
        )
        dataset_all["object_category"] = (
            dataset_all["object_category"]
            .astype(str)
            .str.strip()
        )
        dataset_all["view_id"] = (
            dataset_all["view_id"]
            .astype(str)
            .str.strip()
        )

        if dataset_all.empty:
            raise ValueError(
                "metadata.csv contains no retained rows after status filtering"
            )

        # -------------------------------------------------------
        # Global class mapping BEFORE object-level filtering.
        #
        # This guarantees identical semantic category indices in the
        # train and test datasets.
        # -------------------------------------------------------

        self.categories = sorted(
            pd.unique(
                dataset_all["object_category"]
            ).tolist()
        )

        self.cat_map = {
            category: idx
            for idx, category in enumerate(self.categories)
        }

        self.inv_cat_map = {
            idx: category
            for category, idx in self.cat_map.items()
        }

        self.n_classes = len(self.cat_map)
        self.classes = [self.n_classes]

        # -------------------------------------------------------
        # Optional canonical object split
        # -------------------------------------------------------

        if self.split_mode == "objects":
            dataset = self._filter_object_split(dataset_all)
        else:
            dataset = dataset_all.reset_index(drop=True)

        # -------------------------------------------------------
        # Dataset rows after protocol filtering
        # -------------------------------------------------------

        self.o_categories = list(
            dataset["object_category"].astype(str)
        )

        self.objects = list(
            dataset["object_id"].astype(str)
        )

        self.views = list(
            dataset["view_id"].astype(str)
        )

        if len(self.objects) == 0:
            raise ValueError(
                f"No samples remain for fov_split='{self.fov_split}' "
                f"with split_mode='{self.split_mode}'"
            )

        self.obj_map = {
            obj: idx
            for idx, obj in enumerate(self.objects)
        }

        self.inv_obj_map = {
            idx: obj
            for obj, idx in self.obj_map.items()
        }

        # -------------------------------------------------------
        # Number of dataset samples per object
        # -------------------------------------------------------

        if self.fov_split == "train":
            if self.time_range == 0:
                # Single-frame / duplicated-view mode.
                self.n_views_per_obj = self.n_train_frames
            else:
                # Consecutive temporal pairs.
                # N frames -> N - 1 transitions.
                full_train_pairs = self.n_train_frames - 1

                if full_train_pairs < 1:
                    raise ValueError(
                        "n_train_frames must be >= 2 when time_range != 0"
                    )

                if self.max_train_pairs_per_object is None:
                    self.n_views_per_obj = full_train_pairs
                else:
                    self.n_views_per_obj = min(
                        self.max_train_pairs_per_object,
                        full_train_pairs,
                    )
        else:
            # Classification test returns individual foveations.
            # The training cap never affects evaluation.
            self.n_views_per_obj = self.n_test_frames

        # -------------------------------------------------------
        # ROI directory
        # -------------------------------------------------------

        self.mode_map = {
            "ROI_event_crops": os.path.join(
                "EVENTS",
                "crops",
            ),
            "ROI_event_foveation": os.path.join(
                "EVENTS",
                "fov_events",
            ),
            "ROI_lum_crops": os.path.join(
                "LUM",
                "crops",
            ),
            "ROI_lum_fovblack": os.path.join(
                "LUM",
                "fov_black",
            ),
            "ROI_lum_fovblur": os.path.join(
                "LUM",
                "fov_blur",
            ),
            "ROI_rgb_crops": os.path.join(
                "RGB",
                "crops",
            ),
            "ROI_rgb_fovblack": os.path.join(
                "RGB",
                "fov_black",
            ),
            "ROI_rgb_fovblur": os.path.join(
                "RGB",
                "fov_blur",
            ),
        }

        if self.mode not in self.mode_map:
            raise ValueError(
                f"Unknown mode: {self.mode}"
            )

        # -------------------------------------------------------
        # Simple caches
        # -------------------------------------------------------

        # Frame cache stores file paths, not image pixels.
        self._frames_cache = {}

        # Saccade cache stores the parsed DataFrame.
        self._saccades_cache = {}

        print(
            f"[fov_split={self.fov_split} | split_mode={self.split_mode}] "
            f"Dataset length {len(self.objects) * self.n_views_per_obj} | "
            f"objects {len(self.objects)} | "
            f"samples/object {self.n_views_per_obj} | "
            f"train frames {self.n_train_frames} | "
            f"test frames {self.n_test_frames} | "
            f"max train pairs {self.max_train_pairs_per_object}"
        )

    # ==========================================================
    # Validation and split helpers
    # ==========================================================

    def _validate_split_configuration(self):
        if self.fov_split not in self.VALID_FOV_SPLITS:
            raise ValueError(
                "fov_split must be 'train' or 'test'"
            )

        if self.split_mode not in self.VALID_SPLIT_MODES:
            raise ValueError(
                "split_mode must be 'objects' or 'foveations'"
            )

        if self.n_total_frames < 1:
            raise ValueError(
                "n_total_frames must be >= 1"
            )

        if self.n_train_frames < 1:
            raise ValueError(
                "n_train_frames must be >= 1"
            )

        if self.n_test_frames < 1:
            raise ValueError(
                "n_test_frames must be >= 1"
            )

        if self.n_train_frames > self.n_total_frames:
            raise ValueError(
                "n_train_frames cannot exceed n_total_frames"
            )

        if self.n_test_frames > self.n_total_frames:
            raise ValueError(
                "n_test_frames cannot exceed n_total_frames"
            )

        # Only foveation-level splitting requires temporally disjoint
        # blocks from the SAME object trajectories.
        if (
            self.split_mode == "foveations"
            and (
                self.n_train_frames + self.n_test_frames
                > self.n_total_frames
            )
        ):
            raise ValueError(
                "For split_mode='foveations', "
                "n_train_frames + n_test_frames must be <= "
                "n_total_frames. "
                f"Got {self.n_train_frames} + {self.n_test_frames} > "
                f"{self.n_total_frames}."
            )

        if (
            self.split_mode == "objects"
            and self.object_split_file is None
        ):
            raise ValueError(
                "split_mode='objects' requires object_split_file"
            )

    @staticmethod
    def _repo_root():
        # datasets/fov_saccade.py -> repository root
        return Path(__file__).resolve().parents[1]

    def _resolve_object_split_path(self):
        split_path = Path(str(self.object_split_file)).expanduser()

        if not split_path.is_absolute():
            split_path = self._repo_root() / split_path

        split_path = split_path.resolve()

        if not split_path.is_file():
            raise FileNotFoundError(
                "object_split_file not found: "
                f"{split_path}"
            )

        return split_path

    def _filter_object_split(self, dataset_all):
        split_path = self._resolve_object_split_path()
        object_split = pd.read_csv(split_path)

        required_columns = {
            "object_id",
            "split",
        }

        missing_columns = (
            required_columns - set(object_split.columns)
        )

        if missing_columns:
            raise ValueError(
                f"{split_path.name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        object_split = object_split.copy()
        object_split["object_id"] = (
            object_split["object_id"]
            .astype(str)
            .str.strip()
        )
        object_split["split"] = (
            object_split["split"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        if object_split.empty:
            raise ValueError(
                f"{split_path.name} is empty"
            )

        invalid_values = sorted(
            set(object_split["split"])
            - {"train", "test"}
        )

        if invalid_values:
            raise ValueError(
                f"{split_path.name} contains invalid split values: "
                f"{invalid_values}. Expected only 'train' and 'test'."
            )

        duplicated_ids = object_split[
            object_split["object_id"].duplicated(keep=False)
        ]["object_id"].unique().tolist()

        if duplicated_ids:
            raise ValueError(
                f"{split_path.name} contains duplicated object_id values. "
                f"Examples: {duplicated_ids[:10]}"
            )

        train_objects = set(
            object_split.loc[
                object_split["split"] == "train",
                "object_id",
            ]
        )

        test_objects = set(
            object_split.loc[
                object_split["split"] == "test",
                "object_id",
            ]
        )

        overlap = train_objects & test_objects
        if overlap:
            raise ValueError(
                "object_split_file is not object-disjoint. "
                f"Examples in both train and test: {sorted(overlap)[:10]}"
            )

        if not train_objects:
            raise ValueError(
                f"{split_path.name} contains no train objects"
            )

        if not test_objects:
            raise ValueError(
                f"{split_path.name} contains no test objects"
            )

        # The canonical split may contain objects removed later by dataset
        # trimming. That is valid. The reverse is not: every retained object
        # must have a canonical assignment.
        metadata_objects = set(
            dataset_all["object_id"].astype(str)
        )

        split_objects = train_objects | test_objects
        missing_from_split = metadata_objects - split_objects

        if missing_from_split:
            raise ValueError(
                "Some retained objects in metadata.csv are missing from "
                f"{split_path.name}. Examples: "
                f"{sorted(missing_from_split)[:10]}"
            )

        allowed_objects = (
            train_objects
            if self.fov_split == "train"
            else test_objects
        )

        dataset = dataset_all[
            dataset_all["object_id"].isin(allowed_objects)
        ].reset_index(drop=True)

        if dataset.empty:
            raise ValueError(
                f"No retained metadata rows remain for "
                f"fov_split='{self.fov_split}' after applying "
                f"{split_path.name}"
            )

        retained_unique = dataset["object_id"].nunique()
        canonical_unique = len(allowed_objects)

        print(
            f"[object split] {self.fov_split}: "
            f"{retained_unique}/{canonical_unique} canonical objects "
            f"remain after metadata trimming"
        )

        return dataset

    # ==========================================================
    # Dataset length
    # ==========================================================

    def __len__(self):
        return (
            len(self.objects)
            * self.n_views_per_obj
        )

    # ==========================================================
    # Loading
    # ==========================================================

    def get_obj_dir(
        self,
        id_obj,
    ):
        return os.path.join(
            self.data_root,
            self.objects[id_obj],
            self.views[id_obj],
        )

    def get_frames(
        self,
        id_obj,
    ):
        key = (
            id_obj,
            self.mode,
        )

        if (
            self.cache_per_object
            and key in self._frames_cache
        ):
            return self._frames_cache[key]

        folder = os.path.join(
            self.get_obj_dir(id_obj),
            self.mode_map[self.mode],
        )

        frames = sorted(
            os.path.join(
                folder,
                filename,
            )
            for filename in os.listdir(folder)
            if filename.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".tif",
                    ".tiff",
                )
            )
        )

        if len(frames) != self.n_total_frames:
            raise ValueError(
                f"{self.objects[id_obj]} has "
                f"{len(frames)} frames, expected "
                f"{self.n_total_frames}"
            )

        if self.cache_per_object:
            self._frames_cache[key] = frames

        return frames

    def get_saccades(
        self,
        id_obj,
    ):
        if (
            self.cache_per_object
            and id_obj in self._saccades_cache
        ):
            return self._saccades_cache[id_obj]

        path = os.path.join(
            self.get_obj_dir(id_obj),
            "saccades_dxdy.dat",
        )

        df = pd.read_csv(
            path,
            sep=r"\s+",
        )

        required = {
            "t_us",
            "fx_px",
            "fy_px",
            "dx_px",
            "dy_px",
        }

        if not required.issubset(df.columns):
            raise ValueError(
                f"{path} must contain {sorted(required)}"
            )

        # Zero-displacement actions are valid and keep their temporal
        # alignment with the image sequence.
        if len(df) != self.n_total_frames:
            raise ValueError(
                f"{self.objects[id_obj]} has "
                f"{len(df)} saccades, expected "
                f"{self.n_total_frames}"
            )

        df = df.reset_index(drop=True)

        if self.cache_per_object:
            self._saccades_cache[id_obj] = df

        return df

    def get_image(
        self,
        id_obj,
        id_frame,
    ):
        path = self.get_frames(id_obj)[id_frame]

        with Image.open(path) as img:
            return img.copy()

    def get_action(
        self,
        id_obj,
        id_frame,
    ):
        saccades = self.get_saccades(id_obj)

        return torch.tensor(
            [
                float(saccades.iloc[id_frame]["dx_px"]),
                float(saccades.iloc[id_frame]["dy_px"]),
            ],
            dtype=torch.float32,
        )

    # ==========================================================
    # Dataset
    # ==========================================================

    def __getitem__(
        self,
        idx,
    ):
        id_obj = idx // self.n_views_per_obj
        local_frame = idx % self.n_views_per_obj
        category = self.o_categories[id_obj]

        # ------------------------------------------------------
        # Test: individual foveations
        # ------------------------------------------------------
        # objects:
        #   last n_test_frames of unseen test objects
        #
        # foveations:
        #   last n_test_frames of the same objects used in train
        # ------------------------------------------------------

        if self.fov_split == "test":
            id_frame = self.test_start_frame + local_frame

            img = self.get_image(
                id_obj,
                id_frame,
            )

            return (
                self.transform(img),
                self.cat_map[category],
                id_obj,
            )

        # ------------------------------------------------------
        # Train
        # ------------------------------------------------------

        id_frame = self.train_start_frame + local_frame
        img = self.get_image(
            id_obj,
            id_frame,
        )

        if self.time_range == 0:
            return (
                (
                    self.transform(img),
                    self.transform(img.copy()),
                    np.zeros((2,)),
                ),
                self.cat_map[category],
                id_obj,
            )

        # Consecutive temporal pair: t -> t+1
        new_id_frame = id_frame + 1

        img2 = self.get_image(
            id_obj,
            new_id_frame,
        )

        action = self.get_action(
            id_obj,
            id_frame,
        )

        return (
            (
                self.transform(img),
                self.transform(img2),
                action,
            ),
            self.cat_map[category],
            id_obj,
        )
