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

"""Save one native reference trace, then compare it with selected GPU slots.

Run `python tests/parity_tests/handson_t34.py reference /tmp/t34.npz` followed
by the same command with `compare` to replay both slots. Use `--num-envs 3 --slot 2`
to replay the third slot and independently reset its neighbor. For a full pass
through the gate, generate a trace with `reference /tmp/pass.npz --case success`.
"""

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

ACTUATOR_TEST_ACTION = np.linspace(-0.6, 0.6, 52, dtype=np.float32)


def gate_contact_action(step, obs, start):
    sweep = -0.055 + 0.15 * np.clip((step - 32) / 24, 0, 1)
    target = start[52:55] + [0.0, sweep, 0.045]
    action = np.zeros(52, dtype=np.float32)
    action[:3] = np.arctanh(np.clip((target - obs[:3]) / 0.02, -0.9, 0.9))
    action[26] = 0.15 * np.cos(step / 7)
    action[6:26] = 0.07 * np.sin(step / 8)
    return action


class GatePass:
    """Push the seed-73 ball down the lane, then let it roll through unaided."""

    def __init__(self, start, frame):
        ball = start[52:55]
        self.frame_origin = frame[:3]
        frame_rotation = Rotation.from_quat(frame[[4, 5, 6, 3]])
        self.forward = frame_rotation.apply([0, 1, 0])
        self.orientation = Rotation.from_rotvec(start[3:6])
        direction = (self.frame_origin + 0.12 * self.forward - ball)[:2]
        direction /= np.linalg.norm(direction)
        self.approach_target = ball - 0.060 * self.forward + [0, 0, 0.045]
        self.push_target = ball + np.r_[0.46 * direction, 0.045]
        self.phase = "approach"

    def action(self, step, obs):
        palm = obs[:3]
        if self.phase == "approach" and (
            np.linalg.norm(self.approach_target - palm) < 0.009 or step >= 76
        ):
            self.phase = "push"
        ball_y = np.dot(obs[52:55] - self.frame_origin, self.forward)
        if self.phase == "push" and (ball_y > -0.15 or step >= 140):
            self.retreat_target = palm - 0.09 * self.forward + [0, 0, 0.15]
            self.phase = "retreat"
        if self.phase == "approach":
            target = self.approach_target
        elif self.phase == "push":
            target = self.push_target
        else:
            target = self.retreat_target
        action = np.zeros(52, dtype=np.float32)
        action[:3] = np.arctanh(np.clip((target - palm) / 0.02, -0.95, 0.95))
        rotation = self.orientation * Rotation.from_rotvec(obs[3:6]).inv()
        action[3:6] = np.arctanh(np.clip(rotation.as_rotvec() / 0.10, -0.7, 0.7))
        return action


def save_reference(path, receipt, case):
    from rlinf.envs.sim.handson.task import HandsOnTaskEnv

    env = HandsOnTaskEnv(max_episode_steps=1044)
    try:
        expected_success = case == "success"
        seed = 73 if expected_success else 17
        obs, _ = env.reset(seed=seed)
        native = env.env.unwrapped
        start = obs.copy()
        gate_pass = (
            GatePass(start, native._ycb01_gate_frame_pose) if expected_success else None
        )
        states, actions, rewards, endings, contacts = [start], [], [], [], []
        for i in range(870 if gate_pass else 64):
            action = (
                gate_pass.action(i, obs)
                if gate_pass
                else gate_contact_action(i, obs, start)
            )
            obs, reward, term, trunc, info = env.step(action)
            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            endings.append([term, trunc, info["success"]])
            contacts.append(
                [native._ycb01_hand_contact_seen, native._ycb01_gate_contact_seen]
            )
            if term or trunc:
                break
        assert endings[-1] == [True, False, expected_success]
        assert contacts[-1] == [True, not expected_success]
        assert native._ycb01_failure_reason == (
            None if expected_success else "ball_or_hand_touched_gate"
        )
        failure = str(native._ycb01_failure_reason)
        env.reset(seed=seed)
        targets = native_actuator_targets(native)
        np.savez(
            path,
            seed=seed,
            actions=actions,
            states=states,
            rewards=rewards,
            endings=endings,
            contacts=contacts,
            failure=failure,
            **{f"{side}_actuator_targets": target for side, target in targets.items()},
        )
        print(f"Saved {len(actions)} native steps to {path}", flush=True)
        receipt.write_text("reference", encoding="utf-8")
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        env.close()


def snapshot(env):
    """Read independent copies of the live physics and task buffers for every slot."""
    import torch

    state = {}
    for side, view in env.scene.articulations.items():
        for field in (
            "dof_positions",
            "dof_velocities",
            "dof_position_targets",
            "dof_velocity_targets",
            "link_transforms",
            "link_velocities",
        ):
            state[f"{side}/{field}"] = getattr(view, f"get_{field}")().clone()
    for name, view in env.scene._bodies.items():
        state[f"{name}/pose"] = view.get_transforms().clone()
        state[f"{name}/velocity"] = view.get_velocities().clone()
    for name, value in vars(env.task).items():
        if (
            isinstance(value, torch.Tensor)
            and value.ndim
            and value.shape[0] == env.scene.num_envs
        ):
            state[f"task/{name}"] = value.clone()
    return state


def verify_reset(env, replay_slot, reset_slot):
    import torch

    env.scene.refresh_kinematics()
    before = snapshot(env)
    obs, _ = env.reset(np.array([reset_slot]), np.array([91]))
    after = snapshot(env)
    untouched = torch.arange(env.scene.num_envs, device=env.scene.device) != reset_slot
    for name, value in before.items():
        torch.testing.assert_close(
            value[untouched],
            after[name][untouched],
            rtol=0,
            atol=0,
            msg=lambda why: (
                f"Slot {reset_slot} reset changed another slot's {name}: {why}"
            ),
        )
    assert obs.shape == (1, 55)
    assert env.task.steps[replay_slot].item() == 8
    assert env.task.steps[reset_slot].item() == 0
    assert not torch.equal(
        before["tennis_ball/pose"][reset_slot], after["tennis_ball/pose"][reset_slot]
    )
    assert not torch.equal(
        before["left/dof_positions"][reset_slot],
        after["left/dof_positions"][reset_slot],
    )
    for side, values in env.scene.robot_home.items():
        for name, expected in zip(
            (
                "dof_positions",
                "dof_velocities",
                "dof_position_targets",
                "dof_velocity_targets",
            ),
            values,
            strict=True,
        ):
            torch.testing.assert_close(
                after[f"{side}/{name}"][reset_slot], expected.reshape(-1)
            )
    return len(before)


def orientation_error(states, reference, offset):
    observed = Rotation.from_rotvec(states[:, offset + 3 : offset + 6])
    expected = Rotation.from_rotvec(reference[:, offset + 3 : offset + 6])
    return (observed * expected.inv()).magnitude()


def first_step(flags):
    steps = np.flatnonzero(flags)
    return int(steps[0] + 1) if steps.size else None


def verify_fixture_poses(scene):
    """Check live PhysX poses after the replicated world joints have settled."""
    import torch

    for body in (
        "/World/Task/target/target",
        "/World/Task/rokae_center_components/rokae_center_components",
        "/World/HandsOnRobots/CenterRig/rokae_center/rokae_center",
    ):
        paths = scene._paths(body)
        view = scene._physics_view.create_rigid_body_view(paths)
        assert list(view.prim_paths) == paths
        positions = view.get_transforms()[:, :3] - scene.origins
        torch.testing.assert_close(
            positions, positions[:1].expand_as(positions), atol=1e-3, rtol=0
        )


def native_actuator_targets(native):
    from handson.eef52 import decode_command, live_state

    measured, _ = live_state(native)
    delta = np.tanh(ACTUATOR_TEST_ACTION.reshape(2, 26))
    target = measured.reshape(2, 26).copy()
    target[:, :3] += 0.02 * delta[:, :3]
    rotation = Rotation.from_rotvec(0.10 * delta[:, 3:6])
    target[:, 3:6] = (rotation * Rotation.from_rotvec(target[:, 3:6])).as_rotvec()
    target[:, 6:] += 0.15 * delta[:, 6:]
    native._apply_action(decode_command(target.ravel()))
    native._apply_joint_targets()
    return {
        side: native._joint_targets[side].cpu().numpy().copy()
        for side in native._robots
    }


def verify_actuator_targets(env, trace):
    import torch

    if "right_actuator_targets" not in trace:
        return None
    env.control.apply(
        torch.as_tensor(ACTUATOR_TEST_ACTION, device=env.scene.device).expand(
            env.scene.num_envs, -1
        )
    )
    max_error = 0.0
    for side, view in env.scene.articulations.items():
        actual = view.get_dof_position_targets()
        expected = actual.new_tensor(trace[f"{side}_actuator_targets"]).expand_as(
            actual
        )
        max_error = max(max_error, (actual - expected).abs().max().item())
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0)
    return max_error


def compare(env, trace, replay_slot):
    # All slots start from the same native seed. Each comparison resets a
    # neighbor mid-trajectory while the selected slot replays the reference.
    num_envs = env.scene.num_envs
    reset_slot = (replay_slot + 1) % num_envs
    seed = int(trace["seed"]) if "seed" in trace else 17
    obs, _ = env.reset(np.arange(num_envs), np.full(num_envs, seed))
    np.testing.assert_allclose(
        obs, np.broadcast_to(obs[0], obs.shape), atol=2e-5, rtol=0
    )
    target_error = verify_actuator_targets(env, trace)
    states, rewards, endings, contacts = [obs[replay_slot].copy()], [], [], []
    unchanged_buffers = 0
    neighbor_travel = 0.0
    initial_left = obs[reset_slot, 26:29].copy()
    actions = np.zeros((num_envs, 52), dtype=np.float32)
    for i in range(len(trace["actions"]) + 2):
        actions[replay_slot] = trace["actions"][min(i, len(trace["actions"]) - 1)]
        actions[reset_slot, 26] = 0.6 * np.cos(i / 8)
        actions[reset_slot, 32:52] = 0.1
        obs, reward, term, trunc, info = env.step(actions)
        states.append(obs[replay_slot].copy())
        rewards.append(reward[replay_slot])
        endings.append(
            [term[replay_slot], trunc[replay_slot], info["success"][replay_slot]]
        )
        contacts.append(
            [
                env.task.hand_contact_seen[replay_slot].item(),
                env.task.failure[replay_slot].item() == 4,
            ]
        )
        if i == 7:
            verify_fixture_poses(env.scene)
            neighbor_travel = float(
                np.linalg.norm(obs[reset_slot, 26:29] - initial_left)
            )
            assert neighbor_travel > 1e-3, (
                f"Slot {reset_slot} did not respond to its left-palm command"
            )
            assert np.linalg.norm(obs[replay_slot, :3] - obs[reset_slot, :3]) > 1e-3
            unchanged_buffers = verify_reset(env, replay_slot, reset_slot)
        if i > 7:
            assert env.task.steps[replay_slot].item() == i + 1
            assert env.task.steps[reset_slot].item() == i - 7
        if term[replay_slot] or trunc[replay_slot]:
            break

    length = min(len(trace["states"]), len(states))
    states = np.asarray(states)[:length]
    reference = trace["states"][:length]
    errors = np.abs(states - reference)
    ball_error = np.linalg.norm(states[:, 52:] - reference[:, 52:], axis=1)
    native_steps, parallel_steps = len(trace["actions"]), len(rewards)
    contacts = np.asarray(contacts)
    stats = {
        "num_envs": num_envs,
        "replay_slot": replay_slot,
        "reset_slot": reset_slot,
        "seed": seed,
        "native_steps": native_steps,
        "parallel_steps": parallel_steps,
        "native_ending": trace["endings"][-1].tolist(),
        "parallel_ending": endings[-1],
        "native_ball_travel_m": np.linalg.norm(reference[-1, 52:] - reference[0, 52:]),
        "parallel_ball_travel_m": np.linalg.norm(states[-1, 52:] - states[0, 52:]),
        "max_ball_error_m": ball_error.max(),
        "max_palm_error_m": max(
            np.linalg.norm(errors[:, offset : offset + 3], axis=1).max()
            for offset in (0, 26)
        ),
        "max_palm_angle_error_rad": max(
            orientation_error(states, reference, side).max() for side in (0, 26)
        ),
        "max_finger_error_rad": errors[:, np.r_[6:26, 32:52]].max(),
        "max_actuator_target_error_rad": target_error,
        "mean_reward_abs_error": np.abs(
            rewards[: length - 1] - trace["rewards"][: length - 1]
        ).mean(),
        "mean_shaping_abs_error": np.abs(
            (np.asarray(rewards[: length - 1]) - np.asarray(endings)[: length - 1, 2])
            - (trace["rewards"][: length - 1] - trace["endings"][: length - 1, 2])
        ).mean(),
        "first_hand_ball_step": first_step(contacts[:, 0]),
        "first_gate_contact_step": first_step(contacts[:, 1]),
        "parallel_failure_code": env.task.failure[replay_slot].item(),
        "neighbor_left_travel_before_reset_m": neighbor_travel,
        "unchanged_replay_slot_buffers": unchanged_buffers,
    }
    if "contacts" in trace:
        stats.update(
            native_first_hand_ball_step=first_step(trace["contacts"][:, 0]),
            native_first_gate_contact_step=first_step(trace["contacts"][:, 1]),
            native_failure=str(trace["failure"]),
        )
    print(json.dumps(stats, indent=2, default=lambda value: value.item()), flush=True)
    assert unchanged_buffers > 0
    np.testing.assert_array_equal(endings[-1], trace["endings"][-1])
    assert abs(parallel_steps - native_steps) <= 2
    assert stats["first_hand_ball_step"] is not None
    native_success = bool(trace["endings"][-1, 2])
    expected_failure = "None" if native_success else "ball_or_hand_touched_gate"
    assert stats["parallel_failure_code"] == (0 if native_success else 4)
    if "contacts" in trace:
        assert str(trace["failure"]) == expected_failure
        for name in ("first_hand_ball_step", "first_gate_contact_step"):
            expected = stats["native_" + name]
            if expected is None:
                assert stats[name] is None
            else:
                assert stats[name] is not None and abs(stats[name] - expected) <= 2
    # Physical trajectories in independent GPU scenes can separate slightly
    # after contact. A centimetre is less than one third of this ball's radius.
    assert min(stats["parallel_ball_travel_m"], stats["native_ball_travel_m"]) > 0.02
    assert stats["max_ball_error_m"] < 0.01
    assert stats["max_palm_error_m"] < 0.01
    assert stats["max_palm_angle_error_rad"] < 0.05
    assert stats["max_finger_error_rad"] < 0.05
    assert stats["mean_shaping_abs_error"] < 0.01


def supervise(mode, trace, slots, case, num_envs):
    """Require each fresh Kit process to acknowledge completing all checks."""
    failures = []
    with TemporaryDirectory(prefix="t34-parity-") as directory:
        for slot in slots:
            label = mode if slot is None else f"{mode} slot {slot}"
            receipt = Path(directory, f"{mode}-{slot}.txt")
            command = [
                sys.executable,
                __file__,
                mode,
                str(trace),
                "--receipt",
                str(receipt),
            ]
            if slot is not None:
                command += ["--slot", str(slot), "--num-envs", str(num_envs)]
            if mode == "reference":
                command += ["--case", case]
            result = subprocess.run(command)
            if (
                result.returncode
                or not receipt.is_file()
                or receipt.read_text(encoding="utf-8") != label
            ):
                failures.append(
                    f"{label} (exit {result.returncode}, completion unconfirmed)"
                )
            else:
                print(f"T34_PARITY_PASS {label}", flush=True)
    if failures:
        raise RuntimeError("HandsOn validation failed for " + ", ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "compare"])
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--case",
        choices=["contact", "success"],
        help="Generate the gate-contact (default) or full-pass native trajectory.",
    )
    parser.add_argument(
        "--slot",
        type=int,
        help="Replay only this slot (default: replay each slot).",
    )
    parser.add_argument(
        "--num-envs", type=int, help="GPU slots in compare mode (default: 2)."
    )
    parser.add_argument("--receipt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode == "reference" and (
        args.slot is not None or args.num_envs is not None
    ):
        parser.error("--slot and --num-envs apply to compare mode")
    num_envs = 2 if args.num_envs is None else args.num_envs
    if num_envs < 2:
        parser.error("--num-envs must be at least 2 to test independent reset")
    if args.slot is not None and not 0 <= args.slot < num_envs:
        parser.error(f"--slot must be between 0 and {num_envs - 1}")
    if args.mode == "compare" and args.case is not None:
        parser.error("--case applies to reference mode")
    if args.receipt is None:
        slots = (
            range(num_envs)
            if args.mode == "compare" and args.slot is None
            else (args.slot,)
        )
        supervise(args.mode, args.trace, slots, args.case or "contact", num_envs)
    elif args.mode == "reference":
        save_reference(args.trace, args.receipt, args.case or "contact")
    else:
        from rlinf.envs.sim.handson.batch_task import HandsOnBatchTask

        batch = HandsOnBatchTask(num_envs=num_envs, max_episode_steps=1044)
        try:
            with np.load(args.trace, allow_pickle=False) as trace:
                compare(batch, trace, args.slot)
            args.receipt.write_text(f"compare slot {args.slot}", encoding="utf-8")
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            batch.close()
