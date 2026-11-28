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
    ) -> None:
        from handson.sim.isaaclab import ycb01_semantics

        self.rules = ycb01_semantics
        self.device = torch.device(device)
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
        hand_points = np.asarray(hand_points, dtype=np.float64)
        layouts = []
        for row, seed in enumerate(seeds):
            points = hand_points[row] if hand_points.ndim == 3 else hand_points
            rng = np.random.RandomState(int(seed))
            # HandsOn draws even the fixed (0, 0) T34 table-height interval.
            rng.uniform(0.0, 0.0)
            for _ in range(64):
                layout = self.rules.sample_ycb01_layout(
                    rng, randomize=True, table_top_z=table_top_z
                )
                ball = layout[self.rules.YCB01_BALL_NAME][:3]
                if np.all(np.linalg.norm(points - ball, axis=-1) >= 0.075):
                    layouts.append(layout)
                    break
            else:
                raise RuntimeError(f"T34 found no robot-clear reset for seed {seed}")
        return {
            name: torch.as_tensor(
                np.stack([layout[name] for layout in layouts]), device=self.device
            )
            for name in layouts[0]
        }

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
        """Return shaped reward, termination, truncation and native success per row."""
        self.steps += 1
        success = self.full_passed & (self.failure == 0)
        terminated = success | (self.failure != 0)
        truncated = (self.steps >= self.step_limit) & ~terminated
        distance = self._distance(observation, self.exit_point)
        reward = (success + (self.last_distance - distance)).float()
        self.last_distance = distance
        return reward, terminated, truncated, success
