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

import torch


class ParallelControl:
    """HandsOn EEF52 control on two batched PhysX articulation views."""

    sides = ("right", "left")

    def __init__(self, scene):
        from handson.eef52 import hand_indices
        from isaaclab.controllers import (
            DifferentialIKController,
            DifferentialIKControllerCfg,
        )
        from isaaclab.utils.math import axis_angle_from_quat, quat_mul

        self._axis_angle_from_quat = axis_angle_from_quat
        self._quat_mul = quat_mul
        self._views = scene.articulations
        self._origins = scene.origins
        self._num_envs = len(self._origins)
        self._indices = torch.arange(
            self._num_envs, dtype=torch.int32, device=scene.device
        )
        self._arms = {}
        self._fingers = {}
        self._palms = {}
        self._jacobian_rows = {}
        self._controllers = {}
        self._limits = {}
        self._home = {}
        for side in self.sides:
            robot = scene.robot_config[side]
            view = self._views[side]
            self._arms[side] = robot["arm_ids"]
            self._fingers[side] = robot["hand_ids"]
            self._palms[side] = robot["palm_index"]
            self._jacobian_rows[side] = robot["jacobian_index"]
            names = list(view.shared_metatype.dof_names)
            if (
                names != robot["dof_names"]
                or hand_indices(names, side) != self._fingers[side]
            ):
                raise RuntimeError(f"{side} joint order differs from EEF52")
            palm_name = view.shared_metatype.link_names[self._palms[side]]
            if palm_name != f"{side}_palm_link":
                raise RuntimeError(f"{side} articulation has an unexpected palm index")
            self._controllers[side] = DifferentialIKController(
                DifferentialIKControllerCfg(**robot["ik"]),
                num_envs=self._num_envs,
                device=scene.device,
            )
            self._limits[side] = torch.as_tensor(
                robot["limits"], device=scene.device, dtype=torch.float32
            )
            # PhysX indexed setters take a full (view.count, view.max_dofs)
            # buffer and read only the requested rows.
            self._home[side] = tuple(
                value.to(scene.device).reshape(1, -1).repeat(self._num_envs, 1)
                for value in scene.robot_home[side]
            )

    def reset(self, env_ids: torch.Tensor) -> None:
        """Restore the selected articulations to the native post-reset snapshot."""
        indices = env_ids.to(self._indices).contiguous()
        for side, view in self._views.items():
            position, velocity, position_target, velocity_target = self._home[side]
            view.set_dof_positions(position, indices)
            view.set_dof_velocities(velocity, indices)
            view.set_dof_position_targets(position_target, indices)
            view.set_dof_velocity_targets(velocity_target, indices)

    def _palm(self, side):
        # Low-level PhysX link poses are XYZW. Isaac Lab's 2.x math uses WXYZ.
        pose = self._views[side].get_link_transforms()[:, self._palms[side]]
        return pose[:, :3] - self._origins, pose[:, [6, 3, 4, 5]]

    def measured(self) -> torch.Tensor:
        """Return measured palms and Wuji joints in native right/left EEF52 order."""
        parts = []
        for side in self.sides:
            position, quaternion = self._palm(side)
            joints = self._views[side].get_dof_positions()
            parts.extend(
                (
                    position,
                    self._axis_angle_from_quat(quaternion),
                    joints[:, self._fingers[side]],
                )
            )
        return torch.cat(parts, dim=-1)

    def apply(self, actions: torch.Tensor) -> None:
        """Set one batch of drive targets for the upcoming native control interval."""
        if tuple(actions.shape) != (self._num_envs, 52):
            raise ValueError(
                f"Expected ({self._num_envs}, 52) actions, got {actions.shape}"
            )
        deltas = actions.to(self._origins).tanh().reshape(self._num_envs, 2, 26)
        for index, side in enumerate(self.sides):
            view = self._views[side]
            delta = deltas[:, index]
            position, quaternion = self._palm(side)
            rotvec = 0.10 * delta[:, 3:6]
            half_angle = 0.5 * torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
            # sin(angle/2) / angle with its continuous value at zero.
            increment = torch.cat(
                (half_angle.cos(), 0.5 * torch.sinc(half_angle / math.pi) * rotvec),
                dim=-1,
            )
            goal = torch.cat(
                (position + 0.02 * delta[:, :3], self._quat_mul(increment, quaternion)),
                dim=-1,
            )
            controller = self._controllers[side]
            controller.set_command(goal)
            arms, fingers = self._arms[side], self._fingers[side]
            joints = view.get_dof_positions()
            # Both the palm errors and the geometric Jacobian use the world
            # axes. Isotropic DLS gives the same dq as rotating both to base.
            jacobian = view.get_jacobians()[:, self._jacobian_rows[side]][:, :, arms]
            target = view.get_dof_position_targets().clone()
            target[:, arms] = controller.compute(
                position, quaternion, jacobian, joints[:, arms]
            )
            target[:, fingers] = joints[:, fingers] + 0.15 * delta[:, 6:]
            limits = self._limits[side]
            view.set_dof_position_targets(
                target.clamp(min=limits[:, 0], max=limits[:, 1]), self._indices
            )
