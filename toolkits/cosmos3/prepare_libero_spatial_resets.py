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


def export_resets(root: Path, seed: int, resets_per_task: int) -> None:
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
    env = LiberoEnv(cfg, 1, seed_offset=0, total_num_processes=1, worker_info=None)
    try:
        tasks, episodes = [], []
        meta = root / "meta"
        meta.mkdir()
        image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        schema = pa.schema(
            [
                ("image", image_type),
                ("wrist_image", image_type),
                ("task_index", pa.int64()),
                ("episode_index", pa.int64()),
                ("frame_index", pa.int64()),
            ]
        )
        pattern = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        offset = 0
        for task in range(env.task_suite.get_num_tasks()):
            count = len(env.task_suite.get_task_init_states(task))
            if resets_per_task > count:
                raise ValueError(
                    f"Task {task} has {count} reset states, requested {resets_per_task}"
                )
            for trial in range(resets_per_task):
                obs, _ = env.reset(
                    reset_state_ids=np.array([offset + trial]), seed=[seed]
                )
                external = obs["main_images"].cpu().numpy()
                wrist = obs["wrist_images"].cpu().numpy()
                if external.shape != (1, 256, 256, 3) or wrist.shape != external.shape:
                    raise ValueError(
                        f"Unexpected LIBERO camera shapes {external.shape}, {wrist.shape}"
                    )
                instruction = env.task_suite.get_task(task).language
                if obs["task_descriptions"] != [instruction]:
                    raise ValueError(f"Task {task} returned {obs['task_descriptions']}")
                if trial == 0:
                    tasks.append({"task_index": task, "task": instruction})
                episode = len(episodes)
                row = {
                    "image": png_cell(external[0]),
                    "wrist_image": png_cell(wrist[0]),
                    "episode_index": episode,
                    "task_index": task,
                    "frame_index": 0,
                }
                output = root / pattern.format(
                    episode_chunk=episode // 1000, episode_index=episode
                )
                output.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist([row], schema=schema), output)
                expected = prepare_libero_canvases(external, wrist, 320, 192)[0]
                digest = hashlib.sha256(expected.tobytes()).hexdigest()
                episodes.append(
                    {
                        "episode_index": episode,
                        "task_index": task,
                        "reset_index": trial,
                        "frame_index": 0,
                        "canvas_sha256": digest,
                    }
                )
                print(f"Rendered {episode}: {instruction} (reset {trial})", flush=True)
            offset += count
    finally:
        env.close()

    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "chunks_size": 1000,
                "data_path": pattern,
                "fps": 20,
            }
        )
        + "\n"
    )
    (meta / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in tasks))
    keyframes = [
        {"episode_index": row["episode_index"], "frame_index": 0} for row in episodes
    ]
    dataset = Cosmos3KeyframeDataset(
        OmegaConf.create({"root": str(root), "keyframes": keyframes}), [192, 320]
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

    manifest = {
        "suite": "libero_spatial",
        "seed": seed,
        "task_order_index": 0,
        "reset_gripper_open": bool(cfg.reset_gripper_open),
        "settle_steps": cfg.get("num_steps_wait", 15),
        "camera_size": [256, 256],
        "canvas_size": [192, 320],
        "verified_keyframes": len(dataset),
        "renderer": os.environ.get("MUJOCO_GL"),
        "episodes": episodes,
        "keyframes": keyframes,
    }
    (root / "reset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1140)
    parser.add_argument("--resets-per-task", type=int, default=1)
    args = parser.parse_args()
    if args.resets_per_task < 1:
        parser.error("--resets-per-task must be positive")
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".libero-resets-"
    ) as work:
        staging = Path(work) / "data"
        staging.mkdir()
        export_resets(staging, args.seed, args.resets_per_task)
        staging.rename(destination)
    print(f"Verified and published {destination}")


if __name__ == "__main__":
    main()
