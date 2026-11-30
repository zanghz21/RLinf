# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Export real LIBERO Spatial resets for Cosmos3KeyframeDataset."""

import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf
from PIL import Image


def png_cell(image: np.ndarray) -> dict:
    with io.BytesIO() as encoded:
        Image.fromarray(image).save(encoded, format="PNG")
        return {"path": None, "bytes": encoded.getvalue()}


def export_resets(
    root: Path,
    seed: int,
    resets_per_task: int,
    model_cfg=None,
    action_stats_path: Path | None = None,
    kir_frame: int = 24,
    *,
    initial_seeds: list[int] | None = None,
    base_dataset: Path | None = None,
) -> None:
    """Save two-camera observations and verify their policy inputs after readback."""
    import rlinf
    from rlinf.data.datasets.cosmos3_keyframes import Cosmos3KeyframeDataset
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from rlinf.models.embodiment.cosmos3.closed_loop_io import prepare_libero_canvases

    repo = Path(rlinf.__file__).resolve().parents[1]
    cfg = OmegaConf.load(repo / "examples/embodiment/config/env/libero_spatial.yaml")
    cfg.update(
        {"group_size": 1, "total_num_envs": 1, "specific_reset_id": 0, "seed": seed}
    )
    cfg.video_cfg.save_video = False
    if model_cfg is not None:
        from rlinf.models import get_model

        cfg.action_stats_path = str(action_stats_path)
        cfg.action_normalization = "quantile_rot"
        policy = get_model(model_cfg).eval()
    else:
        policy = None
    meta = root / "meta"
    if base_dataset is None:
        manifest = {}
        tasks, episodes, keyframes = [], [], []
        meta.mkdir()
        pattern = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        chunk_size = 1000
    else:
        manifest = json.loads((base_dataset / "reset-manifest.json").read_text())
        if manifest["suite"] != "libero_spatial":
            raise ValueError("Expected a LIBERO Spatial reset manifest")
        shutil.copytree(base_dataset / "meta", meta)
        shutil.copytree(base_dataset / "data", root / "data")
        info = json.loads((meta / "info.json").read_text())
        pattern, chunk_size = info["data_path"], info["chunks_size"]
        tasks = [
            json.loads(line) for line in (meta / "tasks.jsonl").read_text().splitlines()
        ]
        episodes, keyframes = manifest["episodes"], manifest["keyframes"]
        for record in episodes:
            record.setdefault("seed", manifest["seed"])
    next_episode = max((row["episode_index"] for row in episodes), default=-1) + 1
    existing = {
        (row["task_index"], row["seed"], row["reset_index"]) for row in episodes
    }
    env = LiberoEnv(cfg, 1, seed_offset=0, total_num_processes=1, worker_info=None)
    try:
        image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        schema = pa.schema(
            [
                ("image", image_type),
                ("wrist_image", image_type),
                ("task_index", pa.int64()),
                ("episode_index", pa.int64()),
                ("frame_index", pa.int64()),
                ("cosmos_action", pa.list_(pa.float32(), 10)),
            ]
        )
        offset = 0
        captures = (
            []
            if base_dataset is not None
            else [(seed, trial, policy is not None) for trial in range(resets_per_task)]
        )
        captures.extend((value, value, False) for value in initial_seeds or [])
        for task in range(env.task_suite.get_num_tasks()):
            count = len(env.task_suite.get_task_init_states(task))
            instruction = env.task_suite.get_task(task).language
            if base_dataset is None:
                tasks.append({"task_index": task, "task": instruction})
            for reset_seed, trial, with_kir in captures:
                identity = (task, reset_seed, trial)
                if identity in existing:
                    continue
                if trial >= count:
                    raise ValueError(
                        f"Task {task} has {count} reset states, index {trial} requested"
                    )
                obs, _ = env.reset(
                    reset_state_ids=np.array([offset + trial]), seed=[reset_seed]
                )
                if obs["task_descriptions"] != [instruction]:
                    raise ValueError(f"Task {task} returned {obs['task_descriptions']}")
                episode = next_episode
                next_episode += 1
                observations = [(0, obs, np.zeros(10, dtype=np.float32))]
                if with_kir:
                    observations.extend(
                        capture_kir(env, policy, obs, reset_seed, kir_frame)
                    )
                rows, hashes = [], []
                for frame, obs, action in observations:
                    external = obs["main_images"].cpu().numpy()
                    wrist = obs["wrist_images"].cpu().numpy()
                    if (
                        external.shape != (1, 256, 256, 3)
                        or wrist.shape != external.shape
                    ):
                        raise ValueError(
                            f"Unexpected LIBERO camera shapes {external.shape}, {wrist.shape}"
                        )
                    rows.append(
                        {
                            "image": png_cell(external[0]),
                            "wrist_image": png_cell(wrist[0]),
                            "episode_index": episode,
                            "task_index": task,
                            "frame_index": frame,
                            "cosmos_action": action.tolist(),
                        }
                    )
                    canvas = prepare_libero_canvases(external, wrist, 320, 192)[0]
                    hashes.append(hashlib.sha256(canvas.tobytes()).hexdigest())
                output = root / pattern.format(
                    episode_chunk=episode // chunk_size, episode_index=episode
                )
                output.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(rows, schema=schema), output)
                for row, digest in zip(rows, hashes, strict=True):
                    episodes.append(
                        {
                            "episode_index": episode,
                            "task_index": task,
                            "reset_index": trial,
                            "seed": reset_seed,
                            "frame_index": row["frame_index"],
                            "canvas_sha256": digest,
                        }
                    )
                keyframes.append({"episode_index": episode, "frame_index": 0})
                if with_kir:
                    keyframes.append(
                        {
                            "episode_index": episode,
                            "frame_index": kir_frame,
                            "history_length": 4,
                        }
                    )
                existing.add(identity)
                print(
                    f"Rendered {episode}: task {task}, seed {reset_seed}, reset {trial}",
                    flush=True,
                )
            offset += count
    finally:
        env.close()

    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "chunks_size": chunk_size,
                "data_path": pattern,
                "fps": 20,
            }
        )
        + "\n"
    )
    (meta / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in tasks))
    stored_frames = [
        {"episode_index": row["episode_index"], "frame_index": row["frame_index"]}
        for row in episodes
    ]
    dataset = Cosmos3KeyframeDataset(
        OmegaConf.create({"root": str(root), "keyframes": stored_frames}), [192, 320]
    )
    for i, record in enumerate(episodes):
        sample = dataset[i]
        rgb = (
            sample["start_items"][0]["image"]
            .permute(1, 2, 0)
            .mul(255)
            .round()
            .byte()
            .numpy()
        )
        if sample["task"] != tasks[record["task_index"]]["task"] or (
            hashlib.sha256(rgb.tobytes()).hexdigest() != record["canvas_sha256"]
        ):
            raise ValueError(f"Keyframe {i} differs from its source LIBERO observation")

    manifest.update(
        {
            "suite": "libero_spatial",
            "seed": manifest.get("seed", seed),
            "initial_seeds": sorted(
                {row["seed"] for row in episodes if row["frame_index"] == 0}
            ),
            "task_order_index": 0,
            "reset_gripper_open": bool(cfg.reset_gripper_open),
            "settle_steps": cfg.get("num_steps_wait", 15),
            "camera_size": [256, 256],
            "canvas_size": [192, 320],
            "verified_keyframes": len(keyframes),
            "verified_frames": len(dataset),
            "renderer": os.environ.get("MUJOCO_GL"),
            "episodes": episodes,
            "keyframes": keyframes,
            "kir_frame": kir_frame if policy is not None else manifest.get("kir_frame"),
            "kir_policy_model": model_cfg.model_path
            if policy is not None
            else manifest.get("kir_policy_model"),
        }
    )
    (root / "reset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def capture_kir(env, policy, obs, seed: int, kir_frame: int):
    """Run the base policy in LIBERO and return four consecutive observed transitions."""
    import torch

    from rlinf.envs.action_utils import prepare_actions

    torch.manual_seed(seed)
    history = []
    frame = 0
    while frame < kir_frame:
        actions, _ = policy.predict_action_batch(obs, mode="eval")
        controls = prepare_actions(
            actions,
            env_type="libero",
            model_type="cosmos3",
            num_action_chunks=policy.num_action_chunks,
            action_dim=10,
            env_cfg=env.cfg,
        )
        for local, action in enumerate(controls[0]):
            frame += 1
            obs, _, terminated, _, _ = env.step(action[None], auto_reset=False)
            if terminated[0]:
                raise ValueError(f"LIBERO episode already succeeded at frame {frame}")
            if frame > kir_frame - 4:
                history.append((frame, obs, actions[0, local].float().cpu().numpy()))
            if frame == kir_frame:
                break
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1140)
    parser.add_argument("--resets-per-task", type=int, default=1)
    parser.add_argument("--model-config", type=Path, help="WoVR YAML for KIR capture.")
    parser.add_argument("--action-stats", type=Path)
    parser.add_argument("--kir-frame", type=int, default=24)
    parser.add_argument(
        "--initial-seeds",
        type=int,
        nargs="+",
        help="Add initial frames using each value as both RNG seed and task reset index.",
    )
    parser.add_argument(
        "--base-dataset",
        type=Path,
        help="Copy an existing export and add the requested initial frames.",
    )
    args = parser.parse_args()
    if args.resets_per_task < 1:
        parser.error("--resets-per-task must be positive")
    if bool(args.model_config) != bool(args.action_stats):
        parser.error("KIR capture requires both --model-config and --action-stats")
    if args.base_dataset and (args.model_config or not args.initial_seeds):
        parser.error(
            "--base-dataset requires --initial-seeds and excludes --model-config"
        )
    if any(seed < 0 for seed in args.initial_seeds or []):
        parser.error("--initial-seeds requires nonnegative reset indices")
    if args.kir_frame < 4:
        parser.error("--kir-frame must allow four transitions after the initial frame")
    model_cfg = None
    if args.model_config:
        model_cfg = OmegaConf.load(args.model_config).actor.model
        model_cfg.wovr.lora_enabled = False
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".libero-resets-"
    ) as work:
        staging = Path(work) / "data"
        staging.mkdir()
        export_resets(
            staging,
            args.seed,
            args.resets_per_task,
            model_cfg,
            args.action_stats,
            args.kir_frame,
            initial_seeds=args.initial_seeds,
            base_dataset=args.base_dataset,
        )
        staging.rename(destination)
    print(f"Verified and published {destination}")


if __name__ == "__main__":
    main()
