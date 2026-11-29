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


def _clone_task_environments(stage, num_envs, physics_scene_path):
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from pxr import Gf, Usd, UsdPhysics

    # HandsOn controls its original robots by absolute path. Keep /World as
    # slot zero. A sibling namespace can reference /World without a USD cycle.
    class CloneScene(InteractiveScene):
        @property
        def env_ns(self):
            return "/T34Envs"

    count = num_envs - 1
    scene = CloneScene(
        InteractiveSceneCfg(
            num_envs=count,
            env_spacing=0.0,
            replicate_physics=True,
            # Use explicit collision groups so the original slot participates
            # in the same filtering as the managed slots and shared floor.
            filter_collisions=False,
            clone_in_fabric=False,
        )
    )
    # Reserve the origin for HandsOn. Keep the grid within two metres of
    # zero on each axis: float32 positions tens of metres away change the
    # ball's rolling distance. Collision groups isolate overlapping geometry.
    width = math.ceil(math.sqrt(num_envs))
    slots = np.arange(1, num_envs)
    axis = np.arange(width)
    axis[(width + 1) // 2 :] -= width
    axis = axis * (4.0 / width)
    positions = np.column_stack(
        (axis[slots % width], axis[slots // width], np.zeros_like(slots))
    )
    # GridCloner reuses these transforms in clone_environments().
    scene.cloner.get_clone_transforms(count, position_offsets=positions)

    template = stage.GetPrimAtPath(scene.env_prim_paths[0])
    template.GetReferences().AddInternalReference("/World")
    source = stage.GetPrimAtPath("/World")
    retained = {"Task", "HandsOnRobots", "PhysicsMaterials", "Looks"}
    for child in source.GetChildren():
        if child.GetName() not in retained:
            stage.OverridePrim(
                template.GetPath().AppendChild(child.GetName())
            ).SetActive(False)

    # T34's kinematic floor has the local world frame. Anchor auxiliary rigs
    # to it because the PhysX replicator does not translate a joint's world
    # endpoint for each replica. Keep the fixed-base hands as articulations.
    floor_path = "Task/worldBody/floor"
    floor = template.GetPath().AppendPath(floor_path)
    floor_body = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(floor))
    if not floor_body or not floor_body.GetKinematicEnabledAttr().Get():
        raise RuntimeError("T34 requires a kinematic floor for its fixture anchors")
    # Its PhysX plane extends infinitely in XY. Share the original collider
    # across lanes and retain each local floor body as a joint endpoint.
    stage.GetPrimAtPath(floor.AppendPath("collisions/CollisionPlane")).SetActive(False)
    for prim in Usd.PrimRange(template):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        if bool(body0) != bool(body1):
            attr = joint.GetLocalPos1Attr() if body0 else joint.GetLocalPos0Attr()
            body = stage.GetPrimAtPath((body0 or body1)[0])
            if body.HasAPI(UsdPhysics.ArticulationRootAPI):
                world_end = joint.GetBody1Rel() if body0 else joint.GetBody0Rel()
                world_end.SetTargets([floor])
                joint.CreateExcludeFromArticulationAttr(True)
            else:
                attr.Set(attr.Get() + Gf.Vec3f(*positions[0]))

    scene.clone_environments(copy_from_source=False)
    shared_floor = source.GetPath().AppendPath(floor_path)
    scene.cloner.filter_collisions(
        physics_scene_path,
        "/T34Groups",
        ["/World", *scene.env_prim_paths],
        global_paths=[str(shared_floor)],
    )
    # The shared floor is a descendant of /World. Give it membership only
    # in the global group, which collides with every environment.
    original_group = stage.GetPrimAtPath("/T34Groups/group0")
    Usd.CollectionAPI.Get(original_group, "colliders").CreateExcludesRel().AddTarget(
        shared_floor
    )
    return scene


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

        class NativeT34(HandsOnABCIsaacLabEnv):
            clone_scene = None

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
                    if num_envs > 1:
                        self.clone_scene = _clone_task_environments(
                            self._stage, num_envs, sim.cfg.physics_prim_path
                        )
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
            self.roots = ["/World"]
            self.origins = torch.zeros((1, 3), device=self.device)
            if self.native.clone_scene is not None:
                self.roots.extend(self.native.clone_scene.env_prim_paths)
                self.origins = torch.cat(
                    (self.origins, self.native.clone_scene.env_origins)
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
