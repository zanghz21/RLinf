# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import numpy as np
import torch


class HandsOnBatchTask:
    """Drive a batch of T34 robots and measure contacts at every physics tick."""

    def __init__(
        self,
        num_envs: int,
        max_episode_steps: int,
        task_id: str = "t34_roll_ball_through_gate",
        video_size: tuple[int, int] | None = None,
        scene_asset_dir: str | None = None,
        reward_mode: str = "shaped",
    ) -> None:
        if task_id != "t34_roll_ball_through_gate":
            raise ValueError(f"Expected t34_roll_ball_through_gate, got {task_id}")
        if num_envs < 1 or max_episode_steps < 0:
            raise ValueError(
                f"Invalid batch size {num_envs} or episode limit {max_episode_steps}"
            )

        if reward_mode not in ("shaped", "sparse"):
            raise ValueError(
                f"T34 reward_mode must be shaped or sparse, got {reward_mode!r}"
            )

        from rlinf.envs.sim.handson.parallel_control import ParallelControl
        from rlinf.envs.sim.handson.parallel_scene import T34ParallelScene
        from rlinf.envs.sim.handson.parallel_task import ParallelT34Task

        device = "cuda:0"
        if video_size is not None:
            # Kit needs the unmasked Vulkan/CUDA device list for RTX interop.
            visible_devices = os.environ.pop("CUDA_VISIBLE_DEVICES", "0")
            gpu = visible_devices.split(",")[0]
            if not gpu.isdecimal():
                raise ValueError(f"T34 video requires a numeric GPU index, got {gpu!r}")
            device = f"cuda:{gpu}"

        self.scene = T34ParallelScene(
            num_envs, device, asset_dir=scene_asset_dir, video_size=video_size
        )
        self.control = ParallelControl(self.scene)
        self.task = ParallelT34Task(
            num_envs,
            self.scene.device,
            sim_dt=self.scene.physics_dt,
            control_dt=self.scene.control_dt,
            time_limit=self.scene.time_limit,
            max_episode_steps=max_episode_steps,
            sparse_reward=reward_mode == "sparse",
        )

    def observation(self, poses: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return live EEF52 and ball XYZ in each slot's task frame."""
        return torch.cat((self.control.measured(), poses["tennis_ball"][:, :3]), dim=1)

    def reset(self, ids: np.ndarray, seeds: np.ndarray) -> tuple[np.ndarray, dict]:
        """Restore selected slots without advancing the shared simulation clock."""
        layouts = self.task.sample_layout(
            seeds, self.scene.table_top_z, self.scene.reset_hand_points
        )
        env_ids = torch.as_tensor(ids, device=self.scene.device, dtype=torch.long)
        self.control.reset(env_ids)
        self.scene.write_layout(env_ids, layouts)
        self.scene.refresh_kinematics()
        obs = self.observation(self.scene.body_poses())[env_ids]
        self.task.reset(env_ids, layouts, obs)
        return obs.cpu().numpy(), {}

    def step(self, actions: np.ndarray) -> tuple:
        """Advance all slots by one native control interval."""
        self.control.apply(
            torch.as_tensor(actions, device=self.scene.device, dtype=torch.float32)
        )
        for _ in range(self.scene.n_substeps):
            self.scene.step_physics()
            poses = self.scene.body_poses()
            self.task.substep(poses, *self.scene.contact_forces())
        obs = self.observation(poses)
        reward, terminated, truncated, success = self.task.transition(obs)
        return (
            obs.cpu().numpy(),
            reward.cpu().numpy(),
            terminated.cpu().numpy(),
            truncated.cpu().numpy(),
            {"success": success.cpu().numpy()},
        )

    def close(self) -> None:
        """Release the GPU simulation and Kit application."""
        self.scene.close()

    def render(self) -> np.ndarray:
        """Return all environment RGB images from a single RTX render product."""
        return self.scene.render()
