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

from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.envs.sim.handson.batch_task import HandsOnBatchTask
from rlinf.envs.utils import StepCallback, valid_action_mask_from_counts
from rlinf.envs.venv import SubprocEnvWorker


class HandsOnEnv(gym.Env):
    """Run one GPU PhysX world per rollout worker, with indexed T34 resets."""

    metadata = {"render_fps": 30}
    supports_step_callback = True

    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = cfg.seed + seed_offset
        self.auto_reset = cfg.auto_reset
        if cfg.ignore_terminations:
            raise ValueError(
                "HandsOn requires ignore_terminations=false for native episode endings."
            )
        self._rng = np.random.default_rng([cfg.seed, seed_offset])
        self._ids = np.arange(num_envs)
        self._states = np.empty((num_envs, 55), dtype=np.float32)
        self._elapsed = np.zeros(num_envs, dtype=np.int64)
        self._returns = np.zeros(num_envs, dtype=np.float32)
        self._success = np.zeros(num_envs, dtype=bool)
        self._terminated = np.zeros(num_envs, dtype=bool)
        self._truncated = np.zeros(num_envs, dtype=bool)
        self.is_start = True
        self.update_reset_state_ids()

        init = OmegaConf.to_container(cfg.init_params, resolve=True)
        if cfg.video_cfg.save_video:
            init["video_size"] = (cfg.video_cfg.width, cfg.video_cfg.height)
        factory = partial(
            HandsOnBatchTask,
            num_envs=num_envs,
            max_episode_steps=cfg.max_episode_steps,
            **init,
        )
        # Train and eval each own a Kit lifetime. Every slot in a batch shares it.
        self.env = SubprocEnvWorker(factory, context="spawn")

    def update_reset_state_ids(self) -> None:
        """Sample the layouts to reuse within a fixed-reset rollout."""
        if self.cfg.get("use_fixed_reset_state_ids", False):
            self._reset_seeds = self._rng.integers(2**31, size=self.num_envs)

    def reset(
        self, env_idx: np.ndarray | None = None
    ) -> tuple[dict[str, torch.Tensor], dict]:
        """Reset selected scenes and return a snapshot of the full batch."""
        return self._reset_indices(self._ids if env_idx is None else env_idx), {}

    def capture_image(self) -> np.ndarray:
        """Render batched RGB images of the current scenes."""
        return self.env.render()

    def _reset_indices(self, ids: np.ndarray) -> dict[str, torch.Tensor]:
        if self.cfg.get("use_fixed_reset_state_ids", False):
            seeds = self._reset_seeds[ids]
        else:
            seeds = self._rng.integers(2**31, size=len(ids))
        self._states[ids], _ = self.env.reset(ids=ids, seeds=seeds)
        self._elapsed[ids] = 0
        self._returns[ids] = 0
        self._success[ids] = False
        self._terminated[ids] = False
        self._truncated[ids] = False
        self.is_start = False
        return {"states": torch.from_numpy(self._states.copy())}

    def step(
        self,
        actions: np.ndarray | torch.Tensor,
        *,
        auto_reset: bool = True,
        on_step: StepCallback | None = None,
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step active scenes and call on_step with their results before auto-reset."""
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs, 52):
            raise ValueError(
                f"Expected actions [{self.num_envs}, 52], got {actions.shape}."
            )

        active = ~(self._terminated | self._truncated)
        ids = self._ids[active]
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        if ids.size:
            self.env.send(actions)
            states, reward, terminated, truncated, info = self.env.recv()
            self._states[ids] = states[ids]
            rewards[ids] = reward[ids]
            self._elapsed[ids] += 1
            self._returns[ids] += rewards[ids]
            self._success[ids] |= info["success"][ids]
            self._terminated[ids] = terminated[ids]
            self._truncated[ids] = (truncated & ~terminated)[ids]
        metrics = {
            "success_once": torch.from_numpy(self._success.copy()),
            "return": torch.from_numpy(self._returns.copy()),
            "episode_len": torch.from_numpy(self._elapsed.copy()),
        }
        obs = {"states": torch.from_numpy(self._states.copy())}
        reward = torch.from_numpy(rewards)
        terminations = torch.from_numpy(self._terminated.copy())
        truncations = torch.from_numpy(self._truncated.copy())
        info = {"episode": metrics}
        if on_step is not None:
            on_step(obs, reward, terminations, info)
        if auto_reset and self.auto_reset:
            done = terminations | truncations
            if done.any():
                obs, info = self._handle_auto_reset(done, obs, info)
        info["valid_action_mask"] = torch.from_numpy(active[:, None])
        return obs, reward, terminations, truncations, info

    def chunk_step(
        self,
        chunk_actions: np.ndarray | torch.Tensor,
        *,
        on_step: StepCallback | None = None,
    ) -> tuple[list[dict], torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        """Step an action chunk, calling on_step after each action and before any reset."""
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.detach().float().cpu().numpy()
        actions = np.asarray(chunk_actions)
        if (
            actions.ndim != 3
            or actions.shape[0] != self.num_envs
            or actions.shape[1] == 0
            or actions.shape[2] != 52
        ):
            raise ValueError(
                f"Expected actions [{self.num_envs}, chunk length >= 1, 52], "
                f"got {actions.shape}."
            )
        size = actions.shape[1]
        rewards, observations, infos = [], [], []
        terminations = torch.zeros((self.num_envs, size), dtype=torch.bool)
        truncations = torch.zeros_like(terminations)
        counts = np.zeros(self.num_envs, dtype=np.int64)
        for i in range(size):
            obs, reward, terminated, truncated, info = self.step(
                actions[:, i], auto_reset=False, on_step=on_step
            )
            counts += info.pop("valid_action_mask").numpy()[:, 0]
            observations.append(obs)
            rewards.append(reward)
            infos.append(info)
            terminations[:, i] = terminated
            truncations[:, i] = truncated

        done = terminations[:, -1] | truncations[:, -1]
        if self.auto_reset and done.any():
            observations[-1], infos[-1] = self._handle_auto_reset(
                done, observations[-1], infos[-1]
            )
            # EnvWorker consumes a single terminal observation at the chunk boundary.
            terminations[:, :-1] = False
            truncations[:, :-1] = False
        infos[-1]["valid_action_mask"] = valid_action_mask_from_counts(counts, size)
        return (
            observations,
            torch.stack(rewards, dim=1),
            terminations,
            truncations,
            infos,
        )

    def _handle_auto_reset(
        self, done: torch.Tensor, obs: dict[str, torch.Tensor], info: dict
    ) -> tuple[dict, dict]:
        return self._reset_indices(self._ids[done.numpy()]), {
            "final_observation": obs,
            "final_info": info,
            "_final_observation": done,
            "_final_info": done,
        }

    def close(self) -> None:
        """Release the simulator process that owns this batch."""
        if not self.env.is_closed:
            self.env.close()
