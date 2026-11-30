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

"""Load and clone the exported T34 workcell inside one GPU PhysX scene."""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

DEFAULT_ASSET_DIR = Path("~/.cache/rlinf/handson/t34")


def _grid_origins(num_envs: int, recording: bool) -> np.ndarray:
    width = math.ceil(math.sqrt(num_envs))
    ids = np.arange(num_envs)
    axis = np.arange(width)
    axis[(width + 1) // 2 :] -= width
    # Keep the physics grid near zero to limit world-coordinate rounding.
    # Recording needs space between visible workbenches and robot arms.
    axis = axis * (2.0 if recording else 4.0 / width)
    return np.column_stack((axis[ids % width], axis[ids // width], np.zeros_like(ids)))


def _create_tiled_camera(stage, origins, video_size):
    import carb
    from isaaclab.sensors import TiledCamera, TiledCameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from pxr import Gf, UsdGeom, UsdLux

    light = UsdLux.DomeLight.Define(stage, "/T34VideoFill")
    light.CreateIntensityAttr(750.0)
    carb.settings.get_settings().set("/rtx/rendermode", "RayTracedLighting")

    for env_id, origin in enumerate(origins):
        rig = UsdGeom.Xform.Define(stage, f"/T34Cameras/env_{env_id:05d}")
        eye = Gf.Vec3d(*(origin + [-0.17, -0.52, 1.78]))
        target = Gf.Vec3d(*(origin + [-0.27, 0.015, 0.89]))
        look_at = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        rig.AddTransformOp().Set(look_at.GetInverse())
    width, height = video_size
    return TiledCamera(
        TiledCameraCfg(
            prim_path="/T34Cameras/env_.*/Camera",
            offset=TiledCameraCfg.OffsetCfg(convention="opengl"),
            spawn=PinholeCameraCfg(
                focal_length=22.0,
                horizontal_aperture=21.0,
                clipping_range=(0.04, 5.0),
            ),
            width=width,
            height=height,
            data_types=["rgb"],
        )
    )


class T34ParallelScene:
    """One Isaac Lab simulation with identical workcells and a shared floor."""

    def __init__(
        self,
        num_envs: int,
        device: str = "cuda:0",
        *,
        asset_dir: str | Path | None = None,
        video_size: tuple[int, int] | None = None,
    ) -> None:
        from isaaclab.app import AppLauncher

        self.device = torch.device(device)
        if num_envs < 1 or self.device.type != "cuda":
            raise ValueError("Parallel T34 requires at least one environment and CUDA")
        self.num_envs = num_envs
        bundle = (
            Path(
                asset_dir
                or os.environ.get("HANDSON_T34_ASSET_DIR")
                or DEFAULT_ASSET_DIR
            )
            .expanduser()
            .resolve()
        )
        if not all(
            (bundle / name).is_file()
            for name in ("scene.json", "workcell.usdc", "ground.usdc")
        ):
            raise FileNotFoundError(
                f"T34 scene assets are missing from {bundle}. "
                "Generate them with python -m rlinf.envs.sim.handson.export_scene "
                f"--output-dir {bundle}."
            )
        metadata = json.loads((bundle / "scene.json").read_text(encoding="utf-8"))
        self.control_dt = metadata["control_dt"]
        self.physics_dt = metadata["physics"]["dt"]
        self.n_substeps = metadata["substeps"]
        self.time_limit = metadata["time_limit"]
        self.table_top_z = metadata["table_top_z"]
        self.reset_hand_points = np.asarray(metadata["reset_hand_points"])
        self.robot_config = metadata["robots"]
        self._video_started = False
        self._sim = None
        os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
        self._app = AppLauncher(
            headless=True, enable_cameras=video_size is not None, device=device
        ).app
        try:
            self._load_workcells(bundle, metadata["physics"], video_size)
            self._bind_articulations()
            self._bind_bodies_and_contacts(metadata)
        except BaseException:
            self.close()
            raise

    def _load_workcells(self, bundle: Path, physics: dict, video_size) -> None:
        import omni.usd
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import (
            PhysxCfg,
            RigidBodyMaterialCfg,
            SimulationCfg,
            SimulationContext,
            UsdFileCfg,
        )

        physics = dict(physics)
        physics["physx"] = PhysxCfg(**physics["physx"])
        physics["physics_material"] = RigidBodyMaterialCfg(
            **physics["physics_material"]
        )
        self._sim = SimulationContext(SimulationCfg(device=str(self.device), **physics))
        stage = omni.usd.get_context().get_stage()
        ground = UsdFileCfg(usd_path=str(bundle / "ground.usdc"))
        ground.func("/World/ground", ground)
        scene = InteractiveScene(
            InteractiveSceneCfg(
                num_envs=self.num_envs,
                env_spacing=0.0,
                replicate_physics=True,
                filter_collisions=False,
            )
        )
        positions = _grid_origins(self.num_envs, video_size is not None)
        scene.cloner.get_clone_transforms(self.num_envs, position_offsets=positions)
        stage.GetPrimAtPath(scene.env_prim_paths[0]).GetReferences().AddReference(
            str(bundle / "workcell.usdc")
        )
        scene.clone_environments(copy_from_source=False)
        # USD collision groups keep the compact grid within the PhysX pair
        # budget even when the visual workcells overlap.
        scene.filter_collisions(global_prim_paths=["/World/ground"])
        self.roots = scene.env_prim_paths
        self.origins = scene.env_origins
        self._video_camera = (
            _create_tiled_camera(stage, positions, video_size) if video_size else None
        )
        self._sim.reset()
        self._physics_view = self._sim.physics_sim_view

    def _paths(self, source_path: str) -> list[str]:
        if not source_path.startswith("/World/"):
            raise ValueError(f"Unexpected T34 asset path {source_path}")
        return [root + source_path[len("/World") :] for root in self.roots]

    def _bind_articulations(self) -> None:
        self.articulations = {}
        self.robot_home = {}
        for side, robot in self.robot_config.items():
            paths = self._paths(robot["path"])
            view = self._physics_view.create_articulation_view(paths)
            if list(view.prim_paths) != paths or view.count != self.num_envs:
                raise RuntimeError(
                    f"Could not bind all {side} robot articulations in order"
                )
            position = view.get_dof_positions()
            if position.device != self.device:
                raise RuntimeError(
                    f"PhysX returned {position.device} joint state for {side}"
                )
            self.articulations[side] = view
            self.robot_home[side] = tuple(
                position.new_tensor(row) for row in robot["home"]
            )
            # USD does not capture actuator properties changed by live tensor setters.
            for name, saved_values in robot["drive"].items():
                values = getattr(view, "get_" + name)()
                desired = values.new_tensor(saved_values).expand_as(values)
                if not torch.equal(values, desired):
                    ids = torch.arange(
                        self.num_envs, device=values.device, dtype=torch.int32
                    )
                    getattr(view, "set_" + name)(desired.contiguous(), ids)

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

    def _bind_bodies_and_contacts(self, metadata: dict) -> None:
        self._bodies = {}
        body_paths = metadata["rigid_bodies"]
        for name, path in body_paths.items():
            paths = self._paths(path)
            view = self._physics_view.create_rigid_body_view(paths)
            if list(view.prim_paths) != paths or view.count != self.num_envs:
                raise RuntimeError(f"Could not bind all T34 {name} bodies in order")
            self._bodies[name] = view
        ball = body_paths[metadata["ball_name"]]
        gates = [body_paths[name] for name in metadata["gate_names"]]
        right_hand = metadata["right_hand_contacts"]
        both_hands = metadata["both_hand_contacts"]
        self._hand_ball = self._contact_view(ball, right_hand)
        self._ball_gates = [self._contact_view(ball, [gate]) for gate in gates]
        self._hand_gates = [self._contact_view(gate, both_hands) for gate in gates]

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
        self._sim.step(render=False)

    def render(self) -> np.ndarray:
        """Read one batched RGB frame without advancing physics."""
        camera = self._video_camera
        if camera is None:
            raise RuntimeError("T34 rendering requires video_cfg.save_video=true")
        if not self._video_started:
            for _ in range(8):
                self._sim.render()
            self._video_started = True
        self._sim.render()
        camera.update(self.control_dt)
        return camera.data.output["rgb"].cpu().numpy()

    def contact_forces(self):
        def total(view):
            matrix = view.get_contact_force_matrix(self.physics_dt)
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

    def close(self) -> None:
        """Unsubscribe the standalone timeline callback before closing Kit."""
        if self._sim is not None:
            self._sim.clear_instance()
            self._sim = None
        self._app.close(wait_for_replicator=False)
