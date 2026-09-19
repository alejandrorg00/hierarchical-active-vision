# -*- coding: utf-8 -*-

import numpy as np
import torch

from datasets.fov_saccade import FOVEvent


class FOVGrouped(FOVEvent):
    """Grouped FOVEA sequences for online representation evaluation.

    The object/foveation protocol is inherited directly from ``FOVEvent``.
    ``fov_split`` selects train or test, while ``split_mode`` is passed in
    ``kwargs`` and determines whether that split is object-disjoint or
    foveation-disjoint.
    """

    def __init__(
        self,
        data_root,
        fov_split,
        transform,
        group_n=5,
        group_mode="sliding",
        group_stride=1,
        num_random_groups=1,
        random_seed=0,
        include_actions=False,
        **kwargs,
    ):
        # max_train_pairs_per_object belongs to training-data quantity.
        # It intentionally does not restrict grouped evaluation.
        super().__init__(
            data_root=data_root,
            fov_split=fov_split,
            transform=transform,
            **kwargs,
        )

        self.group_n = int(group_n)
        self.group_mode = str(group_mode)
        self.group_stride = int(group_stride)
        self.num_random_groups = int(num_random_groups)
        self.random_seed = int(random_seed)
        self.include_actions = bool(include_actions)

        # -------------------------------------------------------
        # Frames available for grouping
        # -------------------------------------------------------
        # foveations mode:
        #   train -> first n_train_frames
        #   test  -> last n_test_frames
        #
        # objects mode:
        #   train -> first n_train_frames of train objects
        #   test  -> last n_test_frames of test objects
        # -------------------------------------------------------

        if self.fov_split == "train":
            self.start_frame = self.train_start_frame
            self.available_frames = self.n_train_frames

        elif self.fov_split == "test":
            self.start_frame = self.test_start_frame
            self.available_frames = self.n_test_frames

        else:
            raise ValueError(
                "fov_split must be 'train' or 'test'"
            )

        # -------------------------------------------------------
        # Validation
        # -------------------------------------------------------

        if self.group_n < 1:
            raise ValueError(
                "group_n must be >= 1"
            )

        if self.group_n > self.available_frames:
            raise ValueError(
                f"group_n={self.group_n} exceeds "
                f"{self.available_frames} available frames for "
                f"fov_split='{self.fov_split}', "
                f"split_mode='{self.split_mode}'"
            )

        if self.group_stride < 1:
            raise ValueError(
                "group_stride must be >= 1"
            )

        if self.num_random_groups < 1:
            raise ValueError(
                "num_random_groups must be >= 1"
            )

        if self.group_mode not in {
            "sliding",
            "first",
            "random",
        }:
            raise ValueError(
                "group_mode must be 'sliding', 'first' or 'random'"
            )

        # -------------------------------------------------------
        # Build groups
        # -------------------------------------------------------

        self.group_index = self._build_group_index()

        print(
            f"[fov_split={self.fov_split} | split_mode={self.split_mode}] "
            f"Grouped dataset length {len(self.group_index)} | "
            f"group_n {self.group_n} | "
            f"group_mode {self.group_mode} | "
            f"available frames {self.available_frames} | "
            f"start frame {self.start_frame}"
        )

    def _build_group_index(self):
        max_start = (
            self.available_frames
            - self.group_n
        )

        group_index = []

        for id_obj in range(len(self.objects)):
            if self.group_mode == "first":
                starts = [0]

            elif self.group_mode == "sliding":
                starts = range(
                    0,
                    max_start + 1,
                    self.group_stride,
                )

            else:
                rng = np.random.default_rng(
                    self.random_seed + id_obj
                )

                possible = np.arange(
                    max_start + 1
                )

                replace = (
                    self.num_random_groups
                    > len(possible)
                )

                starts = rng.choice(
                    possible,
                    size=self.num_random_groups,
                    replace=replace,
                )

            for start in starts:
                group_index.append(
                    (
                        id_obj,
                        self.start_frame + int(start),
                    )
                )

        return group_index

    def __len__(self):
        return len(self.group_index)

    def __getitem__(
        self,
        idx,
    ):
        id_obj, start_frame = self.group_index[idx]
        category = self.o_categories[id_obj]

        # -------------------------------------------------------
        # Grouped images
        # -------------------------------------------------------

        imgs = []

        for id_frame in range(
            start_frame,
            start_frame + self.group_n,
        ):
            img = self.get_image(
                id_obj,
                id_frame,
            )

            imgs.append(
                self.transform(img)
            )

        imgs = torch.stack(
            imgs,
            dim=0,
        )

        if not self.include_actions:
            return (
                imgs,
                self.cat_map[category],
                id_obj,
            )

        # -------------------------------------------------------
        # Actions between consecutive images
        # N images -> N - 1 actions
        # -------------------------------------------------------

        actions = []

        for id_frame in range(
            start_frame,
            start_frame + self.group_n - 1,
        ):
            actions.append(
                self.get_action(
                    id_obj,
                    id_frame,
                )
            )

        if actions:
            actions = torch.stack(
                actions,
                dim=0,
            )
        else:
            actions = torch.empty(
                (0, 2),
                dtype=torch.float32,
            )

        return (
            (
                imgs,
                actions,
            ),
            self.cat_map[category],
            id_obj,
        )
