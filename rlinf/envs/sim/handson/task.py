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

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation


class HandsOnTaskEnv(gym.Env):
    """One HandsOn T34 PhysX scene with EEF52 and the measured world ball XYZ."""

    def __init__(
        self,
        task_id: str = "t34_roll_ball_through_gate",
        max_episode_steps: int = 0,
    ) -> None:
        if task_id != "t34_roll_ball_through_gate":
            raise ValueError(f"Expected t34_roll_ball_through_gate, got {task_id}")
        if max_episode_steps < 0:
            raise ValueError(
                f"Expected a nonnegative episode limit, got {max_episode_steps}"
            )

        from handson.tasks import CONFIG_MAPPING

        self.max_episode_steps = max_episode_steps
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (52,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (55,), np.float32)
        self.env = CONFIG_MAPPING[task_id]().get_environment(
            policy_mode=True, headless=True, image_obs=False, hz=0
        )

    def _observation(self, raw: dict) -> np.ndarray:
        # Read EEF52 from the same articulation and frame as the native policy
        # wrapper. The raw transition retains the synchronized object pose.
        self._measured, _ = self.env.control.state()
        ball = raw["state"]["ball_pose"][:3]
        return np.concatenate((self._measured, ball)).astype(np.float32)

    def _distance(self, observation: np.ndarray) -> float:
        ball = observation[52:55]
        return float(
            np.linalg.norm(observation[:3] - ball)
            + np.linalg.norm(ball - self._exit_point)
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the native scene and return both hands and the live ball position."""
        raw, info = self.env.unwrapped.reset(seed=seed, options=options)
        frame = np.asarray(info["gate_frame_pose"], dtype=np.float64)
        normal = Rotation.from_quat(frame[[4, 5, 6, 3]]).apply([0, 1, 0])
        self._exit_point = frame[:3] + normal * info["full_pass_local_y_threshold_m"]
        self._exit_point[2] += info["ball_radius_m"]
        observation = self._observation(raw)
        self._last_distance = self._distance(observation)
        self._steps = 0
        return observation, {"success": False}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute bounded world-frame EEF deltas and score native gate success."""
        delta = np.tanh(np.asarray(action, dtype=np.float32).reshape(2, 26))
        target = self._measured.reshape(2, 26).copy()
        target[:, :3] += 0.02 * delta[:, :3]
        increment = Rotation.from_rotvec(0.10 * delta[:, 3:6])
        target[:, 3:6] = (increment * Rotation.from_rotvec(target[:, 3:6])).as_rotvec()
        target[:, 6:] += 0.15 * delta[:, 6:]
        raw, reward, terminated, truncated, info = self.env.control.step(target.ravel())
        observation = self._observation(raw)
        distance = self._distance(observation)
        reward += self._last_distance - distance
        self._last_distance = distance
        self._steps += 1
        if (
            self.max_episode_steps
            and self._steps >= self.max_episode_steps
            and not terminated
        ):
            truncated = True
        metrics = {"success": bool(info["succeed"])}
        return observation, float(reward), bool(terminated), bool(truncated), metrics

    def close(self) -> None:
        """Release the Isaac Sim application owned by this environment."""
        self.env.close()
