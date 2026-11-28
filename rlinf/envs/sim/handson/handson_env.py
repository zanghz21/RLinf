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
from rlinf.envs.utils import valid_action_mask_from_counts
from rlinf.envs.venv import SubprocEnvWorker


class HandsOnEnv(gym.Env):
    """Run one GPU PhysX world per rollout worker, with indexed T34 resets."""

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
        ids = self._ids if env_idx is None else env_idx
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
        return {"states": torch.from_numpy(self._states.copy())}, {}

    def _step(self, actions: np.ndarray) -> tuple[dict, torch.Tensor, dict]:
        ids = self._ids[~(self._terminated | self._truncated)]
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
        return obs, torch.from_numpy(rewards), {"episode": metrics}

    def step(
        self, actions: np.ndarray | torch.Tensor
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Execute one action per scene and return RLinf batch tensors."""
        obs, reward, term, trunc, info = self.chunk_step(actions[:, None, :])
        return obs[0], reward[:, 0], term[:, 0], trunc[:, 0], info[0]

    def chunk_step(
        self, chunk_actions: np.ndarray | torch.Tensor
    ) -> tuple[list[dict], torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        """Step active scenes and preserve their final observations for bootstrapping."""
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
            counts += ~(self._terminated | self._truncated)
            obs, reward, info = self._step(actions[:, i])
            observations.append(obs)
            rewards.append(reward)
            infos.append(info)
            terminations[:, i] = torch.from_numpy(self._terminated)
            truncations[:, i] = torch.from_numpy(self._truncated)

        done = self._terminated | self._truncated
        if self.auto_reset and done.any():
            final_obs = observations[-1]
            final_info = infos[-1]
            observations[-1], _ = self.reset(self._ids[done])
            infos[-1] = {
                "final_observation": final_obs,
                "final_info": final_info,
                "_final_observation": torch.from_numpy(done),
                "_final_info": torch.from_numpy(done),
            }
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

    def close(self) -> None:
        """Release the simulator process that owns this batch."""
        if not self.env.is_closed:
            self.env.close()
