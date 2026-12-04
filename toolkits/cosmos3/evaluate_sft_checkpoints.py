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

"""Evaluate several Cosmos3 Edge SFT checkpoints in LIBERO Spatial."""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
SAMPLER_CONFIG = REPO / "examples/embodiment/config/cosmos3_wovr.yaml"
WEIGHTS = Path("actor/model_state_dict/full_weights.pt")


def checkpoint_paths(inputs: list[Path]) -> list[Path]:
    paths = []
    for source in inputs:
        source = source.resolve()
        if (source / WEIGHTS).is_file():
            paths.append(source)
            continue
        children = [
            item
            for item in source.glob("global_step_*")
            if item.name.rsplit("_", 1)[-1].isdigit() and (item / WEIGHTS).is_file()
        ]
        if not children:
            raise ValueError(f"No SFT full_weights.pt checkpoints under {source}")
        paths.extend(sorted(children, key=lambda x: int(x.name.rsplit("_", 1)[-1])))
    return list(dict.fromkeys(path.resolve() for path in paths))


def training_config(checkpoint: Path, override: Path | None) -> Path:
    if override is not None:
        return override.resolve(strict=True)
    for parent in checkpoint.parents:
        config = parent / "tensorboard/config.yaml"
        if config.is_file():
            return config
    raise ValueError(
        f"Missing training config for {checkpoint}; supply --training-config"
    )


def worker_environment(gpu: str) -> dict[str, str]:
    project = REPO.parent
    runtime = project / ".baidu-h800-grpo/runtime"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO), env.get("PYTHONPATH")))
    )
    defaults = {
        "COSMOS3_PROJECT_DIR": str(project),
        "LIBERO_CONFIG_PATH": str(runtime / "libero-config"),
        "LIBERO_TYPE": "standard",
        "ROBOT_PLATFORM": "LIBERO",
        "HF_HOME": str(project.parent / "models/.hf-cache"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    }
    for key, value in defaults.items():
        env.setdefault(key, value)
    return env


def run_shards(
    args, checkpoint: Path, config: Path, sampler: Path, directory: Path, gpus
):
    workers = {}
    try:
        for rank, gpu in enumerate(gpus):
            command = [
                sys.executable,
                "-m",
                "toolkits.cosmos3.evaluate_libero_spatial_edge",
                "--checkpoint",
                str(checkpoint),
                "--training-config",
                str(config),
                "--grpo-config",
                str(sampler),
                "--flow-ode",
                "--seed",
                str(args.seed),
                "--horizon",
                str(args.horizon),
                "--batch-size",
                str(args.batch_size),
                "--trials-per-task",
                str(args.trials_per_task),
                "--rank",
                str(rank),
                "--shards",
                str(len(gpus)),
                "--output",
                str(directory / f"rank-{rank}.jsonl"),
                "--video-dir",
                str(directory / "videos"),
                "--video-fps",
                str(args.video_fps),
                "--tasks",
                *map(str, args.tasks),
            ]
            with (directory / f"rank-{rank}.log").open("x") as log:
                workers[rank] = subprocess.Popen(
                    command,
                    cwd=REPO,
                    env=worker_environment(gpu),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        while workers:
            for rank, worker in list(workers.items()):
                code = worker.poll()
                if code is None:
                    continue
                if code != 0:
                    raise RuntimeError(
                        f"Shard {rank} exited {code}. See {directory / f'rank-{rank}.log'}"
                    )
                del workers[rank]
            if workers:
                time.sleep(0.5)
    finally:
        # Each shard owns its LIBERO subprocesses.
        for worker in workers.values():
            try:
                os.killpg(worker.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for worker in workers.values():
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker.wait()


def summarize(
    directory: Path, ranks: int, tasks: list[int], trials_per_task: int, horizon: int
):
    rows = []
    for rank in range(ranks):
        with (directory / f"rank-{rank}.jsonl").open() as source:
            rows.extend(json.loads(line) for line in source)
    expected = Counter(
        (task, trial) for task in tasks for trial in range(trials_per_task)
    )
    actual = Counter((row["task"], row["trial"]) for row in rows)
    if actual != expected:
        raise ValueError(
            "Expected exactly one result for every requested task and trial"
        )
    rows.sort(key=lambda row: (row["task"], row["trial"]))
    for row in rows:
        step = row["success_step"]
        success = row["success"]
        expected_video = f"videos/task-{row['task']:02d}/trial-{row['trial']:03d}.mp4"
        video = directory / expected_video
        if (
            row.get("video") != expected_video
            or not video.is_file()
            or not video.stat().st_size
        ):
            raise ValueError(f"Missing rollout video {video}")
        if type(success) is not bool or (
            (type(step) is not int or not 1 <= step <= horizon)
            if success
            else step is not None
        ):
            raise ValueError(f"Invalid success record for {expected_video}")

    def score(group):
        count = len(group)
        successes = sum(row["success"] for row in group)
        return {
            "successes": successes,
            "episodes": count,
            "success_rate": successes / count,
        }

    by_task = []
    for task in tasks:
        group = [row for row in rows if row["task"] == task]
        (instruction,) = {row["instruction"] for row in group}
        by_task.append({"task": task, "instruction": instruction, **score(group)})
    return {**score(rows), "tasks": by_task, "trials": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoints",
        type=Path,
        nargs="+",
        help="Step directories or parents of global_step_*.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for all checkpoint results.",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        help="Override the SFT run's tensorboard/config.yaml.",
    )
    parser.add_argument("--grpo-config", type=Path, default=SAMPLER_CONFIG)
    parser.add_argument(
        "--gpus", nargs="+", help="GPU IDs, for example --gpus 0 1 2 3."
    )
    parser.add_argument(
        "--tasks", type=int, nargs="+", choices=range(10), default=list(range(10))
    )
    parser.add_argument("--trials-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=480)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Parallel LIBERO environments per GPU.",
    )
    parser.add_argument("--inference-batch-size", type=int, default=16)
    parser.add_argument("--video-fps", type=int, default=20)
    args = parser.parse_args()
    if (
        min(
            args.trials_per_task,
            args.horizon,
            args.video_fps,
            args.batch_size,
            args.inference_batch_size,
        )
        <= 0
        or args.seed < 0
    ):
        parser.error(
            "Expected positive lengths, batch sizes and FPS, and a nonnegative seed"
        )
    args.tasks = sorted(set(args.tasks))
    gpu_ids = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if any(not value or "," in value for value in gpu_ids) or len(set(gpu_ids)) != len(
        gpu_ids
    ):
        parser.error("Expected distinct GPU IDs")
    gpus = gpu_ids[
        : len(args.tasks) * math.ceil(args.trials_per_task / args.batch_size)
    ]
    try:
        checkpoints = [
            (path, training_config(path, args.training_config))
            for path in checkpoint_paths(args.checkpoints)
        ]
        cfg = OmegaConf.load(args.grpo_config)
        model = cfg.actor.model
        model.rollout_batch_size = args.inference_batch_size
        if args.horizon % model.num_action_chunks:
            parser.error("--horizon must be divisible by the policy action chunk")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sampler = output / "sampler.yaml"
    OmegaConf.save(cfg, sampler)
    sampler_info = {
        "method": "Euler Flow ODE",
        "steps": model.num_inference_steps,
        "shift": model.shift,
        "guidance": model.guidance_scale,
        "policy_seed": cfg.actor.seed,
    }
    failed = False
    fields = (
        "checkpoint",
        "task",
        "instruction",
        "successes",
        "episodes",
        "success_rate",
    )
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=fields)
        writer.writeheader()
        for index, (checkpoint, config) in enumerate(checkpoints):
            directory = output / f"{index + 1:03d}-{checkpoint.name}"
            directory.mkdir()
            print(f"Evaluating {checkpoint} on GPU(s) {', '.join(gpus)}", flush=True)
            try:
                run_shards(args, checkpoint, config, sampler, directory, gpus)
                scores = summarize(
                    directory, len(gpus), args.tasks, args.trials_per_task, args.horizon
                )
            except (OSError, ValueError, RuntimeError) as exc:
                failed = True
                (directory / "error.txt").write_text(f"{exc}\n", encoding="utf-8")
                print(
                    f"Evaluation failed for {checkpoint}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            report = {
                "checkpoint": str(checkpoint),
                "training_config": str(config),
                "suite": "libero_spatial",
                "camera": "agentview",
                "sampler": sampler_info,
                "environment_seed": args.seed,
                "horizon": args.horizon,
                "video_fps": args.video_fps,
                **scores,
            }
            (directory / "results.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            overall = {
                field: scores[field]
                for field in ("successes", "episodes", "success_rate")
            }
            writer.writerow(
                {"checkpoint": str(checkpoint), "task": "overall", **overall}
            )
            for task in scores["tasks"]:
                writer.writerow({"checkpoint": str(checkpoint), **task})
            summary.flush()
            print(
                f"{checkpoint.name}: {scores['successes']}/{scores['episodes']} "
                f"({scores['success_rate']:.1%}) — {directory / 'results.json'}",
                flush=True,
            )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
