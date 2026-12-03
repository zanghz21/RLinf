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

import math
from collections.abc import Sequence

import numpy as np
import torch

from rlinf.envs.sim.handson.layout_rng import LayoutRandomState


class ParallelT34Task:
    """Evaluate HandsOn's YCB01 events per PhysX substep in environment-local frames."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        sim_dt: float = 1.0 / 120,
        control_dt: float = 1.0 / 30,
        time_limit: float = 45.0,
        max_episode_steps: int = 0,
        *,
        sparse_reward: bool = False,
    ) -> None:
        from handson.sim.isaaclab import ycb01_semantics

        self.rules = ycb01_semantics
        self.device = torch.device(device)
        self.sparse_reward = sparse_reward
        self.gate_debounce_ticks = math.ceil(
            (ycb01_semantics.YCB01_GATE_DEBOUNCE_S - 1e-12) / sim_dt
        )
        self.lift_debounce_ticks = math.ceil(
            (ycb01_semantics.YCB01_LIFT_DEBOUNCE_S - 1e-12) / sim_dt
        )
        self.step_limit = math.ceil(time_limit / control_dt)
        if max_episode_steps:
            self.step_limit = min(self.step_limit, max_episode_steps)

        self.frame = torch.zeros((num_envs, 7), device=device, dtype=torch.float64)
        self.gate_start = self.frame.new_zeros((num_envs, 2, 3))
        self.exit_point = self.frame.new_zeros((num_envs, 3))
        self.previous_local = self.frame.new_zeros((num_envs, 2))
        self.start_seen = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.hand_contact_seen = torch.zeros_like(self.start_seen)
        self.center_crossed = torch.zeros_like(self.start_seen)
        self.full_passed = torch.zeros_like(self.start_seen)
        # The codes match the upstream ycb01_hidden_state failure field.
        self.failure = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.steps = torch.zeros_like(self.failure)
        self.gate_ticks = torch.zeros_like(self.steps)
        self.lift_ticks = torch.zeros_like(self.steps)
        self.last_distance = self.frame.new_zeros(num_envs)

    def sample_layout(
        self,
        seeds: Sequence[int],
        table_top_z: float,
        hand_points: np.ndarray | torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Sample the original seeded, robot-clear pose distribution for reset rows."""
        if isinstance(hand_points, torch.Tensor):
            hand_points = hand_points.detach().cpu().numpy()
        hand_points = np.atleast_2d(np.asarray(hand_points, dtype=np.float64))
        seeds = np.asarray(seeds)
        rng = LayoutRandomState(seeds)
        # HandsOn consumes a draw even for its fixed (0, 0) table-height range.
        rng.random_sample(1)
        names = (
            *self.rules.YCB01_GATE_BODY_NAMES,
            self.rules.YCB01_BALL_NAME,
            "gate_frame",
        )
        result = np.empty((len(seeds), len(names), 7), dtype=np.float64)
        pending = np.arange(len(seeds))
        invalid_layouts = np.zeros(len(seeds), dtype=int)
        blocked_layouts = np.zeros(len(seeds), dtype=int)
        while pending.size:
            poses, valid = self._layout_proposals(
                rng.random_sample(5)[pending], table_top_z
            )
            points = hand_points[pending] if hand_points.ndim == 3 else hand_points
            distances = np.linalg.norm(points - poses[:, 2, None, :3], axis=-1)
            clear = (distances >= 0.075).all(axis=1)
            accepted = valid & clear
            result[pending[accepted]] = poses[accepted]

            # A geometrically valid proposal starts a fresh inner rejection
            # budget, even if HandsOn subsequently rejects it for hand clearance.
            invalid_layouts[pending] = np.where(valid, 0, invalid_layouts[pending] + 1)
            blocked_layouts[pending] += valid & ~clear
            if (invalid_layouts[pending] >= self.rules.YCB01_LAYOUT_ATTEMPTS).any():
                raise RuntimeError(
                    "YCB01 could not sample a complete collision-clear reset layout"
                )
            exhausted = pending[blocked_layouts[pending] >= 64]
            if exhausted.size:
                raise RuntimeError(
                    f"T34 found no robot-clear reset for seed {seeds[exhausted[0]]}"
                )
            pending = pending[~accepted]

        batch = torch.as_tensor(result, device=self.device)
        return dict(zip(names, batch.unbind(dim=1), strict=True))

    def _layout_proposals(
        self, draws: np.ndarray, table_top_z: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build gate-post, ball and frame poses and check their reset bounds."""
        rules = self.rules
        jitter = rules.YCB01_GATE_CENTER_JITTER_XY
        center = rules.YCB01_GATE_CENTER_XY + (-jitter + 2 * jitter * draws[:, :2])
        yaw_limit = rules.YCB01_GATE_YAW_LIMIT_DEG
        yaw = np.deg2rad(-yaw_limit + 2 * yaw_limit * draws[:, 2])
        x_limit = rules.YCB01_BALL_LOCAL_X_LIMIT_M
        y_min, y_max = rules.YCB01_BALL_LOCAL_Y_RANGE_M
        ball_x = -x_limit + 2 * x_limit * draws[:, 3]
        ball_y = y_min + (y_max - y_min) * draws[:, 4]
        cosine, sine = np.cos(yaw), np.sin(yaw)
        rotation = np.stack((cosine, -sine, sine, cosine), axis=1).reshape(-1, 2, 2)

        sugar, cracker = (
            rules.YCB01_SUGAR_HALF_EXTENTS_M,
            rules.YCB01_CRACKER_HALF_EXTENTS_M,
        )
        radius = rules.YCB01_BALL_RADIUS_M
        half_width = 0.5 * rules.YCB01_GATE_WIDTH_M
        poses = np.zeros((len(draws), 4, 7), dtype=np.float64)
        poses[:, 0, :2] = center - rotation[:, :, 0] * (half_width + sugar[0])
        poses[:, 1, :2] = center + rotation[:, :, 0] * (half_width + cracker[0])
        ball_local = np.stack((ball_x, ball_y), axis=1)
        poses[:, 2, :2] = center + (rotation @ ball_local[:, :, None])[:, :, 0]
        poses[:, 3, :2] = center
        poses[:, :, 2] = table_top_z + np.array([sugar[2], cracker[2], radius, 0.0])
        poses[:, :, 3] = np.cos(0.5 * yaw)[:, None]
        poses[:, :, 6] = np.sin(0.5 * yaw)[:, None]
        poses[:, 2, 3] = 1.0
        poses[:, 2, 6] = 0.0

        # HandsOn tests object centres against the camera bounds and full
        # rotated footprints against the authored table bounds.
        half_extents = np.empty((len(draws), 3, 2))
        half_extents[:, :2] = (
            np.abs(rotation) @ np.stack((sugar[:2], cracker[:2]), axis=1)
        ).transpose(0, 2, 1)
        half_extents[:, 2] = radius
        xy = poses[:, :3, :2]
        lower, upper = rules.YCB01_CAMERA_XY_BOUNDS
        inside = (
            (xy >= lower)
            & (xy <= upper)
            & (xy - half_extents >= [-0.55, -0.80])
            & (xy + half_extents <= [0.25, 0.80])
        )
        valid = inside.all(axis=(1, 2)) & (
            ball_y <= -(radius + rules.YCB01_START_SIDE_MARGIN_M)
        )
        return poses, valid

    @staticmethod
    def _gate_axes(frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Both posts and the virtual frame are reset upright with yaw only.
        w, z = frame[:, 3], frame[:, 6]
        length_sq = w.square() + z.square()
        return (w.square() - z.square()) / length_sq, (2 * w * z) / length_sq

    @classmethod
    def _gate_xy(cls, ball: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        cosine, sine = cls._gate_axes(frame)
        x, y = (ball[:, :2] - frame[:, :2]).unbind(-1)
        return torch.stack((cosine * x + sine * y, cosine * y - sine * x), dim=-1)

    @staticmethod
    def _distance(observation: torch.Tensor, exit_point: torch.Tensor) -> torch.Tensor:
        ball = observation[:, 52:55]
        return torch.linalg.vector_norm(observation[:, :3] - ball, dim=-1) + (
            torch.linalg.vector_norm(ball - exit_point, dim=-1)
        )

    def reset(
        self,
        ids: torch.Tensor,
        layouts: dict[str, torch.Tensor],
        observation: torch.Tensor,
    ) -> None:
        """Initialize only selected rows, from their reset-frame observations."""
        rules = self.rules
        frame = layouts["gate_frame"].double()
        self.frame[ids] = frame
        self.gate_start[ids] = torch.stack(
            [layouts[name][:, :3] for name in rules.YCB01_GATE_BODY_NAMES], dim=1
        ).double()
        if not self.sparse_reward:
            cosine, sine = self._gate_axes(frame)
            exit_point = frame[:, :3].clone()
            exit_point[:, 0] -= sine * rules.YCB01_FULL_PASS_LOCAL_Y_THRESHOLD_M
            exit_point[:, 1] += cosine * rules.YCB01_FULL_PASS_LOCAL_Y_THRESHOLD_M
            exit_point[:, 2] += rules.YCB01_BALL_RADIUS_M
            self.exit_point[ids] = exit_point
            self.last_distance[ids] = self._distance(observation, exit_point)
        local = self._gate_xy(observation[:, 52:55], frame)
        self.previous_local[ids] = local
        self.start_seen[ids] = local[:, 1] <= -(
            rules.YCB01_BALL_RADIUS_M + rules.YCB01_START_SIDE_MARGIN_M
        )
        self.hand_contact_seen[ids] = False
        self.center_crossed[ids] = False
        self.full_passed[ids] = False
        self.failure[ids] = 0
        self.steps[ids] = 0
        self.gate_ticks[ids] = 0
        self.lift_ticks[ids] = 0

    def _crossed_opening(self, local: torch.Tensor, threshold: float) -> torch.Tensor:
        dx, dy = (local - self.previous_local).unbind(-1)
        previous_x, previous_y = self.previous_local.unbind(-1)
        alpha = ((threshold - previous_y) / dy.clamp_min(1e-12)).clamp(0, 1)
        x_at_plane = previous_x + alpha * dx
        return (
            (dy > 1e-12)
            & (previous_y < threshold)
            & (local[:, 1] >= threshold)
            & (x_at_plane.abs() <= self.rules.YCB01_VALID_OPENING_HALF_WIDTH_M)
        )

    def substep(
        self,
        poses: dict[str, torch.Tensor],
        right_hand_ball_force: torch.Tensor,
        ball_gate_forces: torch.Tensor,
        hand_gate_forces: torch.Tensor,
    ) -> None:
        """Consume one measured state and the three filtered PhysX contact channels."""
        rules = self.rules
        radius = rules.YCB01_BALL_RADIUS_M
        ball = poses[rules.YCB01_BALL_NAME][:, :3].double()
        local = self._gate_xy(ball, self.frame)
        self.start_seen |= local[:, 1] <= -(radius + rules.YCB01_START_SIDE_MARGIN_M)
        self.hand_contact_seen |= (
            right_hand_ball_force.double() >= rules.YCB01_HAND_CONTACT_FORCE_N
        )

        bottom = ball[:, 2] - radius
        table = self.frame[:, 2]
        supported = (bottom >= table - 0.010) & (
            bottom <= table + rules.YCB01_LIFT_CLEARANCE_M
        )
        lifted = self.hand_contact_seen & (
            bottom > table + rules.YCB01_LIFT_CLEARANCE_M
        )
        gates = torch.stack(
            [poses[name] for name in rules.YCB01_GATE_BODY_NAMES], dim=1
        ).double()
        translation = torch.linalg.vector_norm(
            gates[:, :, :3] - self.gate_start, dim=-1
        )
        quat = gates[:, :, 3:]
        # dot(current_up, reset_up) for the upright reset posts.
        norm_sq = quat.square().sum(-1).clamp_min(1e-24)
        tilt_cos = 1 - 2 * quat[:, :, 1:3].square().sum(-1) / norm_sq
        gate_moved = (
            (translation > rules.YCB01_GATE_TRANSLATION_LIMIT_M)
            | (tilt_cos < math.cos(math.radians(rules.YCB01_GATE_TILT_LIMIT_DEG)))
        ).any(dim=1)
        self.gate_ticks = torch.where(gate_moved, self.gate_ticks + 1, 0)
        self.lift_ticks = torch.where(lifted, self.lift_ticks + 1, 0)

        gate_debounced = self.gate_ticks >= self.gate_debounce_ticks
        lift_debounced = self.lift_ticks >= self.lift_debounce_ticks
        ball_hit = ball_gate_forces.double().sum(-1) >= rules.YCB01_GATE_CONTACT_FORCE_N
        hand_hit = hand_gate_forces.double().sum(-1) >= rules.YCB01_GATE_CONTACT_FORCE_N
        fell = ~(
            (ball[:, 0] >= -0.55 + radius)
            & (ball[:, 0] <= 0.25 - radius)
            & (ball[:, 1] >= -0.80 + radius)
            & (ball[:, 1] <= 0.80 - radius)
        ) | (bottom < table - 0.050)

        # The native runtime assigns the first failure before evaluating a crossing.
        for condition, code in (
            (gate_debounced, 3),
            (lift_debounced, 1),
            (ball_hit | hand_hit, 4),
            (fell, 2),
        ):
            self.failure = torch.where(
                (self.failure == 0) & condition, code, self.failure
            )
        legal = supported & (self.failure == 0) & ~gate_moved
        self.center_crossed |= (
            legal
            & self.start_seen
            & self.hand_contact_seen
            & self._crossed_opening(local, 0.0)
        )
        self.full_passed |= (
            legal
            & self.center_crossed
            & self._crossed_opening(local, rules.YCB01_FULL_PASS_LOCAL_Y_THRESHOLD_M)
        )
        self.previous_local = local

    def transition(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return reward, termination, truncation and native success per row."""
        self.steps += 1
        success = self.full_passed & (self.failure == 0)
        terminated = success | (self.failure != 0)
        truncated = (self.steps >= self.step_limit) & ~terminated
        if self.sparse_reward:
            reward = success.float()
        else:
            distance = self._distance(observation, self.exit_point)
            reward = (success + (self.last_distance - distance)).float()
            self.last_distance = distance
        return reward, terminated, truncated, success
