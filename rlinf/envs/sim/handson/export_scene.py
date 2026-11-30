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

"""Build the relocatable T34 scene and its runtime metadata from HandsOn."""

import argparse
import json
import os
from pathlib import Path

from rlinf.envs.sim.handson.parallel_scene import DEFAULT_ASSET_DIR

DRIVE_PROPERTIES = (
    "dof_stiffnesses",
    "dof_dampings",
    "dof_limits",
    "dof_max_forces",
    "dof_max_velocities",
    "dof_armatures",
    "dof_friction_coefficients",
)


def _export_usd(native, output_dir: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    flat = native._stage.Flatten()
    stage = Usd.Stage.Open(flat)
    world = stage.GetPrimAtPath("/World")
    for prim in stage.GetPseudoRoot().GetChildren():
        if prim != world and not prim.GetName().startswith("Flattened_Prototype_"):
            stage.RemovePrim(prim.GetPath())
    keep = {"Task", "HandsOnRobots", "Looks", "PhysicsMaterials", "V14Materials"}
    for prim in world.GetChildren():
        if prim.GetName() not in keep | {"HandsOnAppearance"}:
            stage.RemovePrim(prim.GetPath())
    appearance = world.GetPath().AppendChild("HandsOnAppearance")
    for path in ("Room/Environment", "Room/Lights", "Station"):
        stage.RemovePrim(appearance.AppendPath(path))
    room = native.default_appearance_report["room"]
    for path in room["table_targets"]:
        material, _ = UsdShade.MaterialBindingAPI(
            stage.GetPrimAtPath(path)
        ).ComputeBoundMaterial()
        if not material or str(material.GetPath()) != room["bindings"][path]:
            raise RuntimeError(f"T34 export lost the tabletop material on {path}")

    floor = stage.GetPrimAtPath("/World/Task/worldBody/floor")
    plane = floor.GetPath().AppendPath("collisions/CollisionPlane")
    ground = Usd.Stage.CreateInMemory()
    ground.SetDefaultPrim(ground.DefinePrim("/Ground", "Xform"))
    ground_root = ground.GetDefaultPrim().GetPath()
    collider = ground_root.AppendChild("CollisionPlane")
    Sdf.CopySpec(flat, plane, ground.GetRootLayer(), collider)
    plane_xform = UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath(plane)
    )
    UsdGeom.Xformable(ground.GetPrimAtPath(collider)).MakeMatrixXform().Set(plane_xform)
    bound_material, rel = UsdShade.MaterialBindingAPI(
        stage.GetPrimAtPath(plane)
    ).ComputeBoundMaterial(materialPurpose="physics")
    if bound_material:
        material = ground_root.AppendChild("PhysicsMaterial")
        Sdf.CopySpec(flat, bound_material.GetPath(), ground.GetRootLayer(), material)
        UsdShade.MaterialBindingAPI.Apply(ground.GetPrimAtPath(collider)).Bind(
            UsdShade.Material.Get(ground, material), materialPurpose="physics"
        )
    elif rel:
        raise RuntimeError(f"T34 floor's physics material is missing: {rel.GetPath()}")
    ground.GetRootLayer().Export(str(output_dir / "ground.usdc"))
    stage.RemovePrim(plane)

    # Give fixtures a local endpoint, so physics replication translates both
    # bodies of the joint together with the workcell.
    for prim in Usd.PrimRange(world):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel(), joint.GetBody1Rel()
        targets0, targets1 = body0.GetTargets(), body1.GetTargets()
        if bool(targets0) == bool(targets1):
            continue
        body = stage.GetPrimAtPath((targets0 or targets1)[0])
        if body.HasAPI(UsdPhysics.ArticulationRootAPI):
            (body1 if targets0 else body0).SetTargets([floor.GetPath()])
            joint.CreateExcludeFromArticulationAttr(True)

    stage.SetDefaultPrim(world)
    flat.Export(str(output_dir / "workcell.usdc"))


def export_scene(output_dir: Path, device: str) -> None:
    """Export the qualified T34 workcell, plane and live actuator settings."""
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    from handson.sim.isaaclab.ycb01_semantics import (
        YCB01_BALL_NAME,
        YCB01_GATE_BODY_NAMES,
        YCB01_TASK_NAME,
    )
    from handson.tasks.registry import TASKS

    kwargs = dict(TASKS[YCB01_TASK_NAME].native_contract()["constructor"])
    kwargs.update(
        isaac_device=device,
        launch_isaac=True,
        headless=True,
        image_obs=False,
        hz=0,
        time_limit=45.0,
        render_mode="human",
    )
    native = HandsOnABCIsaacLabEnv(YCB01_TASK_NAME, **kwargs)
    try:
        native.reset(seed=0)
        if native._arm_ik_backend != "dls" or not native.default_appearance_report:
            raise RuntimeError("T34 export requires native DLS and verified appearance")
        cfg = native._sim.cfg
        material = cfg.physics_material.to_dict()
        material.pop("func")
        metadata = {
            "physics": {
                "dt": cfg.dt,
                "render_interval": cfg.render_interval,
                "gravity": cfg.gravity,
                "physx": cfg.physx.to_dict(),
                "physics_material": material,
            },
            "control_dt": native._control_dt,
            "substeps": native._n_substeps,
            "time_limit": native._time_limit,
            "table_top_z": native._current_table_top_z(),
            "ball_name": YCB01_BALL_NAME,
            "gate_names": YCB01_GATE_BODY_NAMES,
            "reset_hand_points": [
                point.tolist()
                for side in ("right", "left")
                for point in native._reset_robot_body_points(side)
            ],
            "rigid_bodies": {
                name: str(native._find_rigid_body_prim(name).GetPath())
                for name in (YCB01_BALL_NAME, *YCB01_GATE_BODY_NAMES)
            },
            "right_hand_contacts": native._c04_right_hand_body_paths(),
            "both_hand_contacts": native._c02_hand_body_paths(),
            "robots": {},
        }
        for side, robot in native._robots.items():
            view = robot.root_physx_view
            ik = native._ik_controllers[side].cfg
            metadata["robots"][side] = {
                "path": view.prim_paths[0],
                "dof_names": list(robot.joint_names),
                "arm_ids": list(native._arm_joint_ids[side]),
                "hand_ids": list(native._hand_joint_ids[side]),
                "palm_index": native._ee_body_indices[side],
                "jacobian_index": native._ee_jacobi_indices[side],
                "ik": {
                    key: getattr(ik, key)
                    for key in (
                        "command_type",
                        "use_relative_mode",
                        "ik_method",
                        "ik_params",
                    )
                },
                "limits": robot.data.soft_joint_pos_limits[0].cpu().tolist(),
                "home": [
                    getattr(view, "get_dof_" + field)()[0].cpu().tolist()
                    for field in (
                        "positions",
                        "velocities",
                        "position_targets",
                        "velocity_targets",
                    )
                ],
                "drive": {
                    field: getattr(view, "get_" + field)()[0].cpu().tolist()
                    for field in DRIVE_PROPERTIES
                },
            }
        output_dir.mkdir(parents=True, exist_ok=True)
        _export_usd(native, output_dir)
        (output_dir / "scene.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        native.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ASSET_DIR)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    export_scene(args.output_dir.expanduser(), args.device)
