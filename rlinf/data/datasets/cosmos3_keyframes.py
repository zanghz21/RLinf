# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rlinf.models.embodiment.cosmos3.closed_loop_io import (
    load_lerobot_observation,
    prepare_canvas,
)


class Cosmos3KeyframeDataset(Dataset):
    """Expose curated LeRobot observations as WorldModelEnv reset samples."""

    def __init__(
        self,
        cfg,
        image_size,
        *,
        enable_kir=True,
        condition_frame_length=1,
        camera_mode="concat_view",
    ):
        self.root = Path(cfg.root)
        self.height, self.width = image_size
        if camera_mode not in ("image", "concat_view"):
            raise ValueError(f"Unknown Cosmos3 camera_mode {camera_mode!r}")
        self.include_wrist = camera_mode == "concat_view"
        rows = cfg.get("keyframes")
        if not rows and cfg.get("manifest"):
            rows = json.loads((self.root / cfg.manifest).read_text())["keyframes"]
        self.keyframes = []
        for row in rows or []:
            episode, frame, history = (
                row["episode_index"],
                row["frame_index"],
                row.get("history_length", 0),
            )
            if any(type(i) is not int or i < 0 for i in (episode, frame, history)):
                raise ValueError(
                    "Expected nonnegative episode, frame and history indices"
                )
            if history:
                if not enable_kir:
                    continue
                if history != condition_frame_length - 1 or frame < history:
                    raise ValueError(
                        "KIR history must match the world model condition window"
                    )
            self.keyframes.append((episode, frame, history))
        if not self.keyframes:
            raise ValueError("No Cosmos3 keyframes are configured")
        self.reset_weights = None
        fraction = cfg.get("kir_sampling_fraction")
        if fraction is not None:
            if not 0 <= fraction <= 1:
                raise ValueError("kir_sampling_fraction must be between zero and one")
            kir = torch.tensor([history > 0 for _, _, history in self.keyframes])
            kir_count = int(kir.sum())
            initial_count = len(kir) - kir_count
            if initial_count and kir_count:
                self.reset_weights = torch.where(
                    kir, fraction / kir_count, (1 - fraction) / initial_count
                )

    def __len__(self):
        return len(self.keyframes)

    def __getitem__(self, index):
        episode, frame, history = self.keyframes[index]
        anchor, instruction = self._read_frame(episode, 0 if history else frame)
        sample = {"start_items": [anchor], "task": instruction}
        if history:
            window = []
            for context_frame in range(frame - history + 1, frame + 1):
                item, task = self._read_frame(
                    episode, context_frame, include_action=True
                )
                if task != instruction:
                    raise ValueError("KIR context and reference must share a task")
                window.append(item)
            sample["target_items"] = window
        return sample

    def _read_frame(self, episode, frame, *, include_action=False):
        external, wrist, metadata = load_lerobot_observation(
            self.root,
            episode,
            frame,
            include_action=include_action,
            include_wrist=self.include_wrist,
        )
        canvas, _ = prepare_canvas(external, wrist, self.width, self.height)
        image = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)
        item = {"image": image}
        if include_action:
            action = torch.as_tensor(metadata["cosmos_action"], dtype=torch.float32)
            if action.shape != (10,) or not torch.isfinite(action).all():
                raise ValueError(
                    "KIR requires one finite native 10D action per local frame"
                )
            item["action"] = action
        return item, metadata["instruction"]
