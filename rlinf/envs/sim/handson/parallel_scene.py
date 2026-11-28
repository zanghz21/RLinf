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

"""HandsOn's authored T34 stage, replicated inside one GPU PhysX scene."""

import math

import numpy as np
import torch


def _replicate(stage, roots, origins, physics_scene_path):
    from isaacsim.core.cloner import Cloner
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    # Reference the whole namespace so joints and physics material bindings
    # are remapped together (the ball material lives outside /World/Task).
    # Keep the simulation context's PhysicsScene and global lights singletons.
    source = stage.GetPrimAtPath("/World")
    retained = {"Task", "HandsOnRobots", "PhysicsMaterials", "Looks"}
    omit = [p.GetName() for p in source.GetChildren() if p.GetName() not in retained]
    # A joint with a missing body has a world-space anchor at that end.
    # Moving its parent Xform alone leaves the original world anchor in place.
    world_anchors = []
    for prim in Usd.PrimRange(source):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        if bool(body0) != bool(body1):
            attr = joint.GetLocalPos1Attr() if body0 else joint.GetLocalPos0Attr()
            world_anchors.append(
                (
                    prim.GetPath().MakeRelativePath(source.GetPath()),
                    attr.GetName(),
                    attr.Get(),
                )
            )
    for root, origin in zip(roots[1:], origins[1:], strict=True):
        xform = UsdGeom.Xform.Define(stage, root)
        xform.GetPrim().GetReferences().AddInternalReference("/World")
        xform.AddTranslateOp(opSuffix="envOrigin").Set(Gf.Vec3d(*origin))
        for name in omit:
            stage.OverridePrim(f"{root}/{name}").SetActive(False)
        for path, name, position in world_anchors:
            joint = stage.GetPrimAtPath(xform.GetPath().AppendPath(path))
            joint.GetAttribute(name).Set(position + Gf.Vec3f(*origin))

    # The native cloner installs the scene-wide inverted collision filter and
    # one self-colliding group per lane. Even a ball leaving its own table
    # cannot collide with objects in neighboring lanes.
    if len(roots) > 1:
        Cloner(stage=stage).filter_collisions(physics_scene_path, "/T34Groups", roots)


class T34ParallelScene:
    """One SimulationContext, two batched articulations, three batched bodies."""

    def __init__(self, num_envs: int, device: str = "cuda:0"):
        from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
        from handson.sim.isaaclab.ycb01_semantics import (
            YCB01_BALL_NAME,
            YCB01_GATE_BODY_NAMES,
            YCB01_TASK_NAME,
        )
        from handson.tasks.registry import TASKS

        self.device = torch.device(device)
        if num_envs < 1 or self.device.type != "cuda":
            raise ValueError("Parallel T34 requires at least one environment and CUDA")
        self.num_envs = num_envs
        self.roots = ["/World"] + [f"/World_{i:06d}" for i in range(1, num_envs)]
        width = math.ceil(math.sqrt(num_envs))
        offsets = [
            (3.0 * (i % width), 3.0 * (i // width), 0.0) for i in range(num_envs)
        ]
        roots = self.roots

        class NativeT34(HandsOnABCIsaacLabEnv):
            def _configure_task_simulation_settings(self):
                super()._configure_task_simulation_settings()
                sim = self._sim
                reset = sim.reset

                def reset_with_clones(*args, **kwargs):
                    del sim.reset
                    if not self.default_appearance_report:
                        raise RuntimeError(
                            "T34 requires a verified template before cloning"
                        )
                    _replicate(self._stage, roots, offsets, sim.cfg.physics_prim_path)
                    return reset(*args, **kwargs)

                # The pinned HandsOn runtime installs and verifies the default
                # appearance between this hook and its first PhysX reset.
                sim.reset = reset_with_clones

            def _apply_reset_visual_randomization(self):
                """Keep the verified template appearance fixed during rollouts."""

        kwargs = dict(TASKS[YCB01_TASK_NAME].native_contract()["constructor"])
        kwargs.update(
            isaac_device=str(self.device),
            launch_isaac=True,
            headless=True,
            image_obs=False,
            hz=0,
            time_limit=45.0,
            render_mode="human",
        )
        self.native = NativeT34(YCB01_TASK_NAME, **kwargs)
        self._ball_name = YCB01_BALL_NAME
        self._gate_names = YCB01_GATE_BODY_NAMES
        try:
            self.native.reset(seed=0)
            self.origins = torch.tensor(
                offsets, dtype=torch.float32, device=self.device
            )
            self._physics_view = self.native._task_physics_sim_view
            self.reset_hand_points = np.array(
                [
                    point
                    for side in ("right", "left")
                    for point in self.native._reset_robot_body_points(side)
                ]
            )
            self._bind_articulations()
            self._bind_bodies_and_contacts()
        except BaseException:
            self.close()
            raise

    def _paths(self, source_path):
        if not source_path.startswith("/World/"):
            raise ValueError(f"Unexpected HandsOn source prim {source_path}")
        return [root + source_path[len("/World") :] for root in self.roots]

    def _bind_articulations(self):
        self.articulations = {}
        self.robot_home = {}
        for side, robot in self.native._robots.items():
            paths = self._paths(robot.root_physx_view.prim_paths[0])
            view = self._physics_view.create_articulation_view(paths)
            if list(view.prim_paths) != paths or view.count != self.num_envs:
                raise RuntimeError(
                    f"Could not bind all {side} robot articulations in order"
                )
            q = view.get_dof_positions()
            if q.device.type != "cuda":
                raise RuntimeError(f"PhysX returned {q.device} joint state for {side}")
            self.articulations[side] = view
            self.robot_home[side] = (
                q[0].clone(),
                view.get_dof_velocities()[0].clone(),
                view.get_dof_position_targets()[0].clone(),
                view.get_dof_velocity_targets()[0].clone(),
            )
            # Isaac Lab applies actuator overrides to its source articulation
            # after PhysX loads USD. Transfer those live properties to clones.
            if self.num_envs > 1:
                for property_name in (
                    "dof_stiffnesses",
                    "dof_dampings",
                    "dof_limits",
                    "dof_max_forces",
                    "dof_max_velocities",
                    "dof_armatures",
                    "dof_friction_coefficients",
                ):
                    values = getattr(view, "get_" + property_name)()
                    template = values[:1].expand_as(values)
                    if not torch.equal(values, template):
                        ids = torch.arange(
                            self.num_envs, device=values.device, dtype=torch.int32
                        )
                        getattr(view, "set_" + property_name)(
                            template.contiguous(), ids
                        )

    def _contact_view(self, sensor, filters):
        sensor_paths = self._paths(sensor)
        per_env_filters = list(
            map(list, zip(*(self._paths(p) for p in filters), strict=True))
        )
        view = self._physics_view.create_rigid_contact_view(
            sensor_paths,
            filter_patterns=per_env_filters,
            max_contact_data_count=self.num_envs * max(64, len(filters) * 8),
        )
        if (
            list(view.sensor_paths) != sensor_paths
            or view.sensor_count != self.num_envs
            or not filters
            or view.filter_count != len(filters)
        ):
            raise RuntimeError(f"Incomplete T34 PhysX contact view for {sensor}")
        return view

    def _bind_bodies_and_contacts(self):
        self._bodies = {}
        body_paths = {}
        for name in (self._ball_name, *self._gate_names):
            source = str(self.native._find_rigid_body_prim(name).GetPath())
            paths = self._paths(source)
            view = self._physics_view.create_rigid_body_view(paths)
            if list(view.prim_paths) != paths or view.count != self.num_envs:
                raise RuntimeError(f"Could not bind all T34 {name} bodies in order")
            self._bodies[name] = view
            body_paths[name] = source
        ball = body_paths[self._ball_name]
        right_hand = self.native._c04_right_hand_body_paths()
        both_hands = self.native._c02_hand_body_paths()
        self._hand_ball = self._contact_view(ball, right_hand)
        self._ball_gates = [
            self._contact_view(ball, [body_paths[g]]) for g in self._gate_names
        ]
        self._hand_gates = [
            self._contact_view(body_paths[g], both_hands) for g in self._gate_names
        ]

    def body_poses(self):
        """Return local XYZ and WXYZ orientation for all three moving objects."""
        result = {}
        for name, view in self._bodies.items():
            xyzw = view.get_transforms()
            result[name] = torch.cat(
                (xyzw[:, :3] - self.origins, xyzw[:, 6:], xyzw[:, 3:6]), dim=1
            )
        return result

    def write_layout(self, ids, layouts):
        """Install selected sampled layouts with zero world twist, without stepping."""
        indices = torch.as_tensor(ids, dtype=torch.int32, device=self.device)
        env_ids = indices.long()
        for name, view in self._bodies.items():
            pose = torch.as_tensor(
                layouts[name], dtype=torch.float32, device=self.device
            )
            state = view.get_transforms().clone()
            state[env_ids] = torch.cat(
                (pose[:, :3] + self.origins[env_ids], pose[:, 4:], pose[:, 3:4]), dim=1
            )
            view.set_transforms(state, indices)
            view.set_velocities(torch.zeros_like(view.get_velocities()), indices)

    def refresh_kinematics(self):
        self._physics_view.update_articulations_kinematic()

    def step_physics(self):
        self.native._sim.step(render=False)

    def contact_forces(self):
        def total(view):
            matrix = view.get_contact_force_matrix(self.native._sim_dt)
            return (
                torch.linalg.vector_norm(matrix, dim=-1)
                .reshape(self.num_envs, -1)
                .sum(1)
            )

        return (
            total(self._hand_ball),
            torch.stack([total(view) for view in self._ball_gates], dim=1),
            torch.stack([total(view) for view in self._hand_gates], dim=1),
        )

    def close(self):
        self.native.close()
