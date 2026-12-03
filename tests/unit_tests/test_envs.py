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

"""Heterogeneous env modes, and the observations env workers send the policy."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import rlinf.workers.env.env_worker as env_worker_module
from rlinf.config import (
    resolve_env_mode_cfg,
    validate_embodied_cfg,
    validate_env_policy_fields,
    validate_env_training_cfg,
    validate_eval_env_cfg,
)
from rlinf.data.schema.embodied_types import PolicyInput
from rlinf.envs.layout import EnvLayout
from rlinf.envs.policy_obs import PolicyObsSpec
from rlinf.utils.metric_utils import compute_evaluate_metrics
from rlinf.workers.env.env_worker import EnvWorker


def _env(env_type: str, total_num_envs: int, **fields) -> dict:
    return {
        "env_type": env_type,
        "total_num_envs": total_num_envs,
        "rollout_epoch": 1,
        "max_steps_per_rollout_epoch": 80,
        "max_episode_steps": 80,
        "auto_reset": False,
        "ignore_terminations": False,
        "group_size": 1,
        "video_cfg": {"save_video": False},
        **fields,
    }


def _hetero_mode(**envs: dict):
    return OmegaConf.create({"envs": envs})


def test_handson_t34_appends_live_world_ball_position(monkeypatch):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    from rlinf.envs.sim.handson.task import HandsOnTaskEnv

    measured = np.linspace(-0.5, 0.5, 52, dtype=np.float32)
    scene = Mock()
    scene.control.state.return_value = (measured, {})
    poses = [
        {"state": {"ball_pose": [x, y, 0.83, 1, 0, 0, 0]}}
        for x, y in [(0.1, -0.12), (0.13, -0.08)]
    ]
    scene.unwrapped.reset.return_value = (
        poses[0],
        {
            "gate_frame_pose": [0, 0, 0.8, 1, 0, 0, 0],
            "full_pass_local_y_threshold_m": 0.08,
            "ball_radius_m": 0.03,
        },
    )
    scene.control.step.return_value = (poses[1], 0.0, False, False, {"succeed": False})
    tasks = ModuleType("handson.tasks")
    factory = Mock()
    factory.return_value.get_environment.return_value = scene
    tasks.CONFIG_MAPPING = {"t34_roll_ball_through_gate": factory}
    monkeypatch.setitem(sys.modules, "handson.tasks", tasks)

    env = HandsOnTaskEnv()
    initial, _ = env.reset(seed=17)
    next_state, *_ = env.step(np.zeros(52, dtype=np.float32))
    scene.unwrapped.reset.assert_called_once_with(seed=17, options=None)
    for state, raw in zip((initial, next_state), poses, strict=True):
        assert state.dtype == np.float32
        np.testing.assert_allclose(state, [*measured, *raw["state"]["ball_pose"][:3]])


def test_handson_preserves_terminal_observations_and_native_success(monkeypatch):
    from rlinf.envs import get_env_cls
    from rlinf.envs.sim.handson import handson_env

    class FakeTask:
        """Replace the external Kit scene with a deterministic two-step episode."""

        def __init__(self, num_envs, max_episode_steps):
            self.limit = max_episode_steps
            self.steps = np.zeros(num_envs, dtype=np.int64)

        def reset(self, ids, seeds):
            self.steps[ids] = 0
            return np.zeros((len(ids), 55), dtype=np.float32), {}

        def step(self, action):
            self.steps += 1
            success = action[:, 0] > 0
            truncated = (self.steps == self.limit) & ~success
            state = np.repeat(self.steps[:, None], 55, axis=1).astype(np.float32)
            return (
                state,
                np.full(len(action), 0.25),
                success,
                truncated,
                {"success": success},
            )

        def close(self):
            pass

    monkeypatch.setattr(handson_env, "HandsOnBatchTask", FakeTask)
    cfg = OmegaConf.create(
        _env(
            "handson",
            2,
            seed=42,
            max_episode_steps=2,
            auto_reset=True,
            init_params={},
        )
    )
    env = get_env_cls("handson")(cfg, 2, 0, 1, None)
    try:
        initial, _ = env.reset()
        action = np.zeros((2, 2, 52), dtype=np.float32)
        action[0, 0, 0] = 1
        obs, rewards, term, trunc, infos = env.chunk_step(action)
        assert initial["states"].shape == (2, 55)
        assert obs[-1]["states"].count_nonzero() == 0
        assert term.tolist() == [[False, True], [False, False]]
        assert trunc.tolist() == [[False, False], [False, True]]
        assert rewards.tolist() == [[0.25, 0], [0.25, 0.25]]
        assert infos[-1]["valid_action_mask"].tolist() == [[True, False], [True, True]]
        assert infos[-1]["final_observation"]["states"][:, 0].tolist() == [1, 2]
        episode = infos[-1]["final_info"]["episode"]
        assert episode["success_once"].tolist() == [True, False]
        assert episode["episode_len"].tolist() == [1, 2]
        assert episode["return"].tolist() == [0.25, 0.5]

        obs, _, term, _, info = env.step(action[:, 0], auto_reset=False)
        assert term.tolist() == [True, False]
        assert obs["states"][:, 0].tolist() == [1, 1]
        assert "final_observation" not in info
        obs, reward, term, trunc, info = env.step(action[:, 1])
        assert term.tolist() == [True, False]
        assert trunc.tolist() == [False, True]
        assert reward.tolist() == [0, 0.25]
        assert info["valid_action_mask"].tolist() == [[False], [True]]
        assert info["final_observation"]["states"][:, 0].tolist() == [1, 2]
        assert obs["states"].count_nonzero() == 0
    finally:
        env.close()


def test_homogeneous_mode_is_hosted_unchanged_by_every_worker():
    mode_cfg = OmegaConf.create(_env("libero", 8))
    layout = EnvLayout(mode_cfg, world_size=2, path="env.train")

    assignment = layout.assign(1)

    assert assignment.cfg is mode_cfg
    assert (assignment.name, assignment.rank, assignment.world_size) == (None, 1, 2)
    assert layout.mode_fields() == {}
    metrics = {"success_once": torch.ones(2)}
    assert assignment.scoped(metrics) == metrics


def test_listed_envs_get_contiguous_worker_blocks_sized_by_their_share():
    mode_cfg = _hetero_mode(libero=_env("libero", 48), maniskill=_env("maniskill", 16))
    layout = EnvLayout(mode_cfg, world_size=4, path="env.train")

    hosted = [(a.name, a.rank, a.world_size) for a in map(layout.assign, range(4))]

    assert hosted == [
        ("libero", 0, 3),
        ("libero", 1, 3),
        ("libero", 2, 3),
        ("maniskill", 0, 1),
    ]
    assert layout.assign(3).cfg is mode_cfg.envs.maniskill


@pytest.mark.parametrize(
    ("libero_fields", "agreed"),
    [
        ({}, {"max_steps_per_rollout_epoch": 80, "max_episode_steps": 80}),
        ({"max_episode_steps": 300, "max_steps_per_rollout_epoch": 320}, {}),
    ],
)
def test_heterogeneous_mode_carries_only_the_loop_fields_its_envs_agree_on(
    libero_fields, agreed
):
    mode_cfg = _hetero_mode(
        libero=_env("libero", 8, **libero_fields),
        maniskill=_env("maniskill", 8),
    )

    fields = EnvLayout(mode_cfg, world_size=2, path="env.train").mode_fields()

    assert fields == {
        "total_num_envs": 16,
        "rollout_epoch": 1,
        "auto_reset": False,
        "ignore_terminations": False,
        **agreed,
    }


@pytest.mark.parametrize(
    ("mode", "world_size", "match"),
    [
        # 64 envs on 2 workers is 32 per worker, which 48 LIBERO envs cannot fill.
        (
            {
                "envs": {
                    "libero": _env("libero", 48),
                    "maniskill": _env("maniskill", 16),
                }
            },
            2,
            r"libero.total_num_envs must be a multiple of 32",
        ),
        (
            {
                "max_steps_per_rollout_epoch": 80,
                "envs": {
                    "libero": _env("libero", 8),
                    "maniskill": _env("maniskill", 8, max_steps_per_rollout_epoch=40),
                },
            },
            2,
            r"env.train.max_steps_per_rollout_epoch is 80, but the envs under "
            r"env.train.envs set max_steps_per_rollout_epoch to",
        ),
        (
            {"video_cfg": {"save_video": False}, "envs": {"libero": _env("libero", 8)}},
            1,
            r"env.train.video_cfg would apply to none of them",
        ),
        (
            {
                "total_num_envs": 32,
                "envs": {
                    "libero": _env("libero", 8),
                    "maniskill": _env("maniskill", 8),
                },
            },
            2,
            r"env.train.total_num_envs is 32, but the envs under env.train.envs give 16",
        ),
        (
            {"envs": {"libero": {"total_num_envs": 8}}},
            1,
            r"env.train.envs.libero must be an env config with env_type",
        ),
        (
            {"envs": {"libero": _env("libero", 0)}},
            1,
            r"total_num_envs must be a positive int",
        ),
    ],
)
def test_layout_rejects_modes_its_workers_cannot_run(mode, world_size, match):
    with pytest.raises(ValueError, match=match):
        EnvLayout(OmegaConf.create(mode), world_size=world_size, path="env.train")


def test_each_env_reports_its_own_metrics_beside_the_overall_ones():
    layout = EnvLayout(
        _hetero_mode(libero=_env("libero", 4), maniskill=_env("maniskill", 2)),
        world_size=3,
        path="env.eval",
    )
    success_per_rank = [
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 0.0]),
    ]

    metrics = compute_evaluate_metrics(
        [
            {
                "success_once": success,
                **layout.assign(rank).scoped({"success_once": success}),
            }
            for rank, success in enumerate(success_per_rank)
        ]
    )

    assert float(metrics["success_once"]) == pytest.approx(0.5)
    assert float(metrics["libero/success_once"]) == pytest.approx(0.75)
    assert float(metrics["maniskill/success_once"]) == pytest.approx(0.0)
    assert metrics["num_trajectories"] == 6


def test_env_worker_runs_its_env_on_the_workers_hosting_that_env(monkeypatch):
    created = []

    class Simulator:
        def __init__(self, cfg, num_envs, seed_offset, total_num_processes, **_):
            created.append((cfg.env_type, num_envs, seed_offset, total_num_processes))

    requested = []

    def get_env_cls(env_type, env_cfg):
        requested.append(env_type)
        return Simulator

    monkeypatch.setattr(env_worker_module, "get_env_cls", get_env_cls)
    mode_cfg = _hetero_mode(
        libero=_env("libero", 8),
        maniskill=_env(
            "maniskill", 8, override_cfgs=[{"scene": "first"}, {"scene": "second"}]
        ),
    )
    worker = object.__new__(EnvWorker)
    worker.cfg = OmegaConf.create({"env": {}})
    worker.stage_num = 2
    worker._worker_info = None
    worker.use_reward_model = False
    worker.use_realworld_reward = False
    # The last of 4 workers is the second of the 2 hosting ManiSkill.
    worker.train_assignment = EnvLayout(mode_cfg, 4, "env.train").assign(3)
    worker.eval_assignment = None

    worker.update_env_cfg()
    worker._setup_env_and_wrappers(
        worker.train_assignment, num_envs_per_stage=2, insert_delay=False
    )

    assert requested == ["maniskill"]
    assert created == [("maniskill", 2, 2, 4), ("maniskill", 2, 3, 4)]
    assert mode_cfg.envs.maniskill.override_cfg.scene == "second"


def test_config_gives_a_heterogeneous_mode_the_loop_fields_rollout_reads():
    mode_cfg = _hetero_mode(libero=_env("libero", 8), maniskill=_env("maniskill", 8))
    OmegaConf.set_struct(mode_cfg, True)

    resolve_env_mode_cfg(mode_cfg, "env.train", env_world_size=2)

    assert mode_cfg.total_num_envs == 16
    assert mode_cfg.max_steps_per_rollout_epoch == 80
    assert mode_cfg.max_episode_steps == 80
    assert mode_cfg.auto_reset is False


def test_spec_normalizes_masked_and_unmasked_trajectories_to_their_own_length():
    layout = EnvLayout(
        _hetero_mode(
            libero=_env(
                "libero", 4, max_episode_steps=300, max_steps_per_rollout_epoch=320
            ),
            maniskill=_env("maniskill", 4, ignore_terminations=True),
        ),
        world_size=2,
        path="env.train",
    )
    libero, maniskill = layout.spec_of_rank(0), layout.spec_of_rank(1)

    assert (libero.name, libero.ranks) == ("libero", range(0, 1))
    assert (libero.has_loss_mask, libero.reference_length) == (True, 300)
    assert (maniskill.has_loss_mask, maniskill.reference_length) == (False, 80)
    assert libero.chunk_steps(num_action_chunks=8) == 40
    assert layout.spec("maniskill") is maniskill


@pytest.mark.parametrize(
    ("env_weighting", "expected"),
    [
        # 4 LIBERO trajectories of 320 steps and 8 ManiSkill ones of 80 steps.
        ("trajectory", {"libero": 160.0, "maniskill": 160.0}),
        ("sample", {"libero": 320.0, "maniskill": 80.0}),
    ],
)
def test_env_weighting_picks_one_shared_or_one_own_length_per_env(
    env_weighting, expected
):
    layout = EnvLayout(
        _hetero_mode(
            libero=_env(
                "libero", 4, max_episode_steps=320, max_steps_per_rollout_epoch=320
            ),
            maniskill=_env("maniskill", 4, rollout_epoch=2),
        ),
        world_size=2,
        path="env.train",
    )

    assert layout.reference_lengths(env_weighting) == expected


def test_one_env_keeps_its_own_length_under_either_weighting():
    layout = EnvLayout(OmegaConf.create(_env("libero", 8)), world_size=2, path="p")

    assert layout.reference_lengths("trajectory") == {None: 80.0}
    assert layout.reference_lengths("sample") == {None: 80.0}
    with pytest.raises(ValueError, match="'trajectory' or 'sample', got 'episode'"):
        layout.reference_lengths("episode")


def test_each_env_sees_the_algorithm_with_its_own_group_size_and_overrides():
    layout = EnvLayout(
        _hetero_mode(
            libero=_env("libero", 8, group_size=8),
            maniskill=_env("maniskill", 8, group_size=4),
        ),
        world_size=2,
        path="env.train",
    )
    algorithm_cfg = OmegaConf.create(
        {
            "group_size": 2,
            "gamma": 1.0,
            "envs": {"maniskill": {"gamma": 0.99, "loss_weight": 2.0}},
        }
    )

    libero = layout.spec("libero").algorithm_cfg(algorithm_cfg)
    maniskill = layout.spec("maniskill").algorithm_cfg(algorithm_cfg)

    assert (libero.group_size, libero.gamma, libero.get("loss_weight")) == (
        8,
        1.0,
        None,
    )
    assert (maniskill.group_size, maniskill.gamma, maniskill.loss_weight) == (
        4,
        0.99,
        2.0,
    )
    assert "envs" not in maniskill


def _training_cfg(algorithm=None, runner=None, **envs):
    return OmegaConf.create(
        {
            "env": {"train": {"envs": envs}},
            "algorithm": {"loss_type": "actor_critic", **(algorithm or {})},
            "runner": runner or {},
        }
    )


@pytest.mark.parametrize(
    ("algorithm", "runner", "match"),
    [
        ({"envs": {"metaworld": {}}}, None, r"must name an env under env.train.envs"),
        (
            {"envs": {"libero": {"group_size": 4}}},
            None,
            r"may set \['loss_weight'.*got \['group_size'\]",
        ),
        ({"adv_norm_scope": "rank"}, None, r"must be 'env' or 'all', got 'rank'"),
        (
            {"adv_type": "grpo", "adv_norm_scope": "all"},
            None,
            r"adv_norm_scope='all' sets the scope .* got adv_type='grpo'",
        ),
        (
            {"adv_type": "gae", "adv_norm_scope": "all", "normalize_advantages": False},
            None,
            r"normalize_advantages=False",
        ),
        (
            {"adv_type": "raw", "adv_norm_scope": "all"},
            None,
            r"normalize_advantages=False",
        ),
        (
            {"adv_type": "gae_dynamic", "adv_norm_scope": "all"},
            None,
            r"got adv_type='gae_dynamic'",
        ),
        (
            {"adv_type": "grpo", "group_size": 8},
            None,
            r"so env.train.envs.libero needs group_size > 1, got 1",
        ),
        (
            {"loss_type": "embodied_nft"},
            None,
            r"heterogeneous NFT needs algorithm.env_weighting='sample'",
        ),
        (
            {"envs": {"libero": {"loss_weight": 0.0}}},
            None,
            r"Expected a positive loss_weight for env.train.envs.libero, got 0.0",
        ),
        (
            {"envs": {"maniskill": {"loss_weight": -0.5}}},
            None,
            r"Expected a positive loss_weight for env.train.envs.maniskill, got -0.5",
        ),
        ({}, {"use_training_pipeline": True}, r"runner.use_training_pipeline"),
    ],
)
def test_config_rejects_per_env_settings_the_run_cannot_honor(algorithm, runner, match):
    cfg = _training_cfg(
        algorithm, runner, libero=_env("libero", 8), maniskill=_env("maniskill", 8)
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=match):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


@pytest.mark.parametrize(("maniskill_steps", "accepted"), [(80, True), (84, False)])
def test_config_checks_the_horizon_of_each_eval_env(maniskill_steps, accepted):
    # The envs' horizons differ, so env.eval itself carries none.
    cfg = OmegaConf.create(
        {
            "env": {
                "eval": {
                    "envs": {
                        "libero": _env("libero", 8, max_steps_per_rollout_epoch=320),
                        "maniskill": _env(
                            "maniskill", 8, max_steps_per_rollout_epoch=maniskill_steps
                        ),
                    }
                }
            }
        }
    )

    if accepted:
        assert validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8) == 8
        return
    with pytest.raises(
        AssertionError, match=r"env.eval.envs.maniskill.max_steps_per_rollout_epoch"
    ):
        validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8)


def test_config_keeps_reward_models_to_one_env_configuration():
    cfg = _training_cfg(libero=_env("libero", 8), maniskill=_env("maniskill", 8))
    cfg.reward = {"use_reward_model": True}
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=r"reward.use_reward_model"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


def test_config_runs_listed_envs_only_on_the_hf_rollout_backend():
    # The SGLang eval worker reads one loop per mode, as on a homogeneous run.
    cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "task_type": "embodied"},
            "actor": {"model": {"model_type": "openvla_oft"}},
            "rollout": {"rollout_backend": "sglang"},
            "algorithm": {},
            "env": {
                "eval": {
                    "envs": {
                        "libero": _env("libero", 8),
                        "maniskill": _env("maniskill", 8),
                    }
                }
            },
        }
    )

    with pytest.raises(
        AssertionError, match=r"only rollout_backend='huggingface' runs listed envs"
    ):
        validate_embodied_cfg(cfg)


def test_config_needs_each_env_split_evenly_across_actors_in_whole_groups():
    # One worker of 8 ManiSkill envs feeds 4 actors 2 envs each, which splits
    # its groups of 4.
    cfg = _training_cfg(
        libero=_env("libero", 8), maniskill=_env("maniskill", 8, group_size=4)
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)
    with pytest.raises(AssertionError, match=r"4 shards of whole groups of 4"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=4)


@pytest.mark.parametrize(
    ("model_type", "accepted"), [("openvla_oft", True), ("openpi", False)]
)
def test_config_gives_per_env_action_statistics_only_to_a_policy_that_reads_them(
    model_type, accepted
):
    cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "envs": {
                        "libero": _env("libero", 8),
                        "maniskill": _env("maniskill", 8, unnorm_key="bridge_orig"),
                    }
                }
            }
        }
    )
    model_cfg = OmegaConf.create({"model_type": model_type})

    if accepted:
        validate_env_policy_fields(cfg, model_cfg)
        return
    with pytest.raises(
        AssertionError,
        match=r"maniskill.unnorm_key is read by model_type \['openvla_oft'\], "
        r"got 'openpi'",
    ):
        validate_env_policy_fields(cfg, model_cfg)


def test_config_keeps_smooth_intervention_to_a_homogeneous_mode():
    mode_cfg = _hetero_mode(
        real=_env("real", 1, smooth_intervene=True), maniskill=_env("maniskill", 1)
    )

    with pytest.raises(
        AssertionError, match="real.smooth_intervene requires a homogeneous"
    ):
        resolve_env_mode_cfg(mode_cfg, "env.train", env_world_size=2)


def test_policy_obs_spec_leaves_observations_alone_when_unset():
    obs = {"main_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8)}

    spec = PolicyObsSpec.from_cfg(OmegaConf.create(_env("libero", 1)))

    assert spec.apply(obs) is obs


def test_observations_of_different_simulators_conform_to_one_policy_batch():
    # LIBERO sends a 256x256 main and wrist view; this ManiSkill scene sends
    # one 480x640 view and a differently sized state.
    libero_obs = {
        "main_images": torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8),
        "wrist_images": torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros(2, 8),
        "task_descriptions": ["open the drawer", "open the drawer"],
    }
    maniskill_obs = {
        "main_images": torch.randint(0, 256, (1, 480, 640, 3), dtype=torch.uint8),
        "wrist_images": None,
        "extra_view_images": None,
        "states": torch.zeros(1, 7),
        "task_descriptions": ["put the carrot on the plate"],
    }
    spec = PolicyObsSpec.from_cfg(
        OmegaConf.create(
            {
                "policy_obs": {
                    "keys": ["main_images", "task_descriptions"],
                    "image_size": [224, 224],
                }
            }
        )
    )

    batch = PolicyInput.merge(
        [
            PolicyInput(obs=spec.apply(libero_obs)),
            PolicyInput(obs=spec.apply(maniskill_obs)),
        ]
    )

    assert batch.obs["main_images"].shape == (3, 224, 224, 3)
    assert batch.obs["main_images"].dtype == torch.uint8
    assert batch.obs["wrist_images"] is None
    assert batch.obs["states"] is None
    assert batch.obs["task_descriptions"] == [
        "open the drawer",
        "open the drawer",
        "put the carrot on the plate",
    ]
    assert libero_obs["wrist_images"] is not None


def test_policy_obs_spec_resizes_stacked_views_and_keeps_pixel_values():
    spec = PolicyObsSpec(image_size=[2, 2])
    obs = {
        "wrist_images": np.full((1, 3, 4, 4, 3), 200, dtype=np.uint8),
        "states": torch.ones(1, 7),
    }

    conformed = spec.apply(obs)

    assert conformed["wrist_images"].shape == (1, 3, 2, 2, 3)
    assert torch.equal(
        conformed["wrist_images"], torch.full((1, 3, 2, 2, 3), 200, dtype=torch.uint8)
    )
    assert conformed["states"] is obs["states"]


def test_policy_obs_spec_passes_control_entries_through_and_conforms_history():
    active_mask = torch.tensor([True, False])
    frame_mask = torch.ones(2, 3, dtype=torch.bool)
    history = {
        "main_images": torch.zeros(2, 3, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(2, 3, 4, 4, 3, dtype=torch.uint8),
        "frame_mask": frame_mask,
    }
    obs = {
        "main_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
        "states": torch.zeros(2, 8),
        "active_mask": active_mask,
        "history": history,
    }

    conformed = PolicyObsSpec(keys=["main_images"], image_size=[2, 2]).apply(obs)

    assert conformed["states"] is None
    assert conformed["active_mask"] is active_mask
    assert conformed["history"]["main_images"].shape == (2, 3, 2, 2, 3)
    assert conformed["history"]["wrist_images"] is None
    assert conformed["history"]["frame_mask"] is frame_mask
    assert history["main_images"].shape == (2, 3, 4, 4, 3)


@pytest.mark.parametrize("only_eval", [True, False])
def test_psi0_validation_checks_each_listed_env(only_eval):
    from rlinf.config import _validate_psi0_eval_cfg, _validate_psi0_train_cfg

    mode = "eval" if only_eval else "train"
    cfg = OmegaConf.create(
        {
            "runner": {
                "only_eval": only_eval,
                "val_check_interval": -1,
                "rtc": {"enabled": False},
                "enable_decoupled_mode": False,
            },
            "rollout": {
                "rollout_backend": "huggingface",
                "collect_prev_infos": not only_eval,
                "recompute_logprobs": False,
            },
            "actor": {
                "model": {
                    "num_action_chunks": 24,
                    "action_dim": 36,
                    "add_value_head": True,
                    "psi0": {
                        "plan_horizon": 30,
                        "overlap_horizon": 6,
                        "sampler": (
                            "deterministic_euler"
                            if only_eval
                            else "stochastic_transition"
                        ),
                        "rtc": {"enabled": True},
                    },
                },
                "fsdp_config": {"use_orig_params": True},
            },
            "algorithm": {"adv_type": "gae", "loss_type": "actor_critic"},
            "critic": {"use_critic_model": False},
            "env": {
                mode: {
                    "envs": {
                        "a": {"env_type": "simple", "total_num_envs": 1},
                        "b": {"env_type": "simple", "total_num_envs": 1},
                    }
                }
            },
        }
    )
    OmegaConf.set_struct(cfg, True)
    validator = _validate_psi0_eval_cfg if only_eval else _validate_psi0_train_cfg

    validator(cfg, cfg.actor.model, only_eval)

    cfg.env[mode].envs.b.env_type = "libero"
    with pytest.raises(AssertionError, match=r"env_type='simple'"):
        validator(cfg, cfg.actor.model, only_eval)


def test_policy_obs_spec_rejects_keys_the_policy_batch_does_not_carry():
    with pytest.raises(ValueError, match=r"unknown keys \['main_image'\]"):
        PolicyObsSpec(keys=["main_image"])


def test_policy_obs_spec_aligns_missing_camera_keys_across_eval_obs():
    from rlinf.data.schema.embodied_types import batch_format

    spec = PolicyObsSpec(keys=["main_images", "task_descriptions"], image_size=[8, 8])
    libero_obs = {
        "main_images": torch.zeros(2, 16, 16, 3),
        "wrist_images": torch.zeros(2, 16, 16, 3),
        "states": torch.zeros(2, 7),
        "task_descriptions": ["pick", "place"],
    }
    maniskill_obs = {
        "main_images": torch.zeros(2, 12, 20, 3),
        "states": torch.zeros(2, 8),
        "task_descriptions": ["put", "stack"],
    }
    assert batch_format(spec.apply(libero_obs)) == batch_format(
        spec.apply(maniskill_obs)
    )


def test_validate_eval_env_cfg_defaults_missing_group_size():
    eval_cfg = _env("d4rl", 4)
    eval_cfg.pop("group_size")
    cfg = OmegaConf.create({"env": {"eval": eval_cfg}})
    OmegaConf.set_struct(cfg, True)
    assert (
        validate_eval_env_cfg(cfg, env_world_size=2, stage_num=1, num_action_chunks=8)
        == 2
    )


def test_config_needs_grpo_envs_to_stop_trajectories_at_their_first_done():
    cfg = _training_cfg(
        {"adv_type": "grpo"},
        libero=_env("libero", 8, group_size=2),
        maniskill=_env("maniskill", 8, group_size=2, ignore_terminations=True),
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=r"env.train.envs.maniskill needs"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


def test_handson_layout_random_state_matches_numpy_across_twists():
    from rlinf.envs.sim.handson.layout_rng import LayoutRandomState

    seeds = np.array([0, 73, 73, 2**32 - 1], dtype=np.uint32)
    streams = [np.random.RandomState(seed) for seed in seeds]
    batch = LayoutRandomState(seeds)
    for count in (1, 700):
        expected = np.stack([stream.random_sample(count) for stream in streams])
        np.testing.assert_array_equal(batch.random_sample(count), expected)


def test_handson_batched_layouts_match_seeded_native_resets():
    pytest.importorskip("handson")
    from handson.sim.isaaclab import ycb01_semantics as rules

    from rlinf.envs.sim.handson.parallel_task import ParallelT34Task

    # The first proposal for seed 4461692 places the ball outside the camera.
    seeds = np.array([4461692, 73, 73, 0, 2**32 - 1], dtype=np.uint32)
    table_z = 0.947
    points = np.zeros((len(seeds), 1, 3))
    expected = []
    for row, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        rng.uniform(0, 0)  # Native table-height draw.
        layout = rules.sample_ycb01_layout(rng, randomize=True, table_top_z=table_z)
        if row in (1, 3):
            points[row, 0] = layout[rules.YCB01_BALL_NAME][:3]
            while (
                np.linalg.norm(points[row, 0] - layout[rules.YCB01_BALL_NAME][:3])
                < 0.075
            ):
                layout = rules.sample_ycb01_layout(
                    rng, randomize=True, table_top_z=table_z
                )
        expected.append(layout)

    batch = ParallelT34Task(len(seeds), "cpu")
    layouts = batch.sample_layout(seeds, table_z, points)
    selected = np.array([4, 1, 0])
    partial = batch.sample_layout(
        seeds[selected], table_z, torch.from_numpy(points[selected])
    )
    assert layouts.keys() == expected[0].keys()
    for name, poses in layouts.items():
        assert poses.dtype == torch.float64
        np.testing.assert_allclose(
            poses, np.stack([row[name] for row in expected]), atol=2e-15, rtol=0
        )
        torch.testing.assert_close(partial[name], poses[selected], rtol=0, atol=0)


def test_handson_layout_accepts_last_robot_clear_attempt():
    pytest.importorskip("handson")
    from handson.sim.isaaclab import ycb01_semantics as rules

    from rlinf.envs.sim.handson.parallel_task import ParallelT34Task

    seed = 73
    rng = np.random.RandomState(seed)
    rng.uniform(0, 0)
    candidates = [
        rules.sample_ycb01_layout(rng, randomize=True, table_top_z=0.89)
        for _ in range(64)
    ]
    balls = np.stack([layout[rules.YCB01_BALL_NAME][:3] for layout in candidates])
    # Place a hand point just inside each rejected ball's clearance radius,
    # on the side opposite the final ball. Only proposal 64 can be accepted.
    away = balls[:-1] - balls[-1]
    points = balls[:-1] + 0.07499 * away / np.linalg.norm(away, axis=1, keepdims=True)
    batch = ParallelT34Task(1, "cpu")
    layouts = batch.sample_layout([seed], 0.89, points)
    for name, expected in candidates[-1].items():
        np.testing.assert_allclose(layouts[name][0], expected, atol=2e-15, rtol=0)

    with pytest.raises(RuntimeError, match="73"):
        batch.sample_layout([seed], 0.89, np.vstack((points, balls[-1])))


@pytest.mark.parametrize("sparse_reward", [False, True])
def test_handson_batched_events_match_original_substep_checker(sparse_reward):
    pytest.importorskip("handson")
    from handson.sim.isaaclab import ycb01_semantics as rules
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv

    from rlinf.envs.sim.handson.parallel_task import ParallelT34Task

    n = 8
    batch = ParallelT34Task(n, "cpu", max_episode_steps=5, sparse_reward=sparse_reward)
    layouts = batch.sample_layout(range(n), 0.89, np.zeros((1, 3)))
    poses = {key: value.clone() for key, value in layouts.items()}
    ball = poses[rules.YCB01_BALL_NAME]
    obs = torch.zeros((n, 55))
    obs[:, 52:] = ball[:, :3]
    batch.reset(torch.arange(n), layouts, obs)
    oracles = []
    rotations = []
    for i in range(n):
        env = HandsOnABCIsaacLabEnv(
            rules.YCB01_TASK_NAME,
            launch_isaac=False,
            image_obs=False,
            hz=0,
            randomize=True,
        )
        env.reset(seed=i)
        native_layout = rules.sample_ycb01_layout(
            env._random, randomize=True, table_top_z=env._current_table_top_z()
        )
        for name, expected in native_layout.items():
            np.testing.assert_array_equal(layouts[name][i], expected)
        frame = layouts["gate_frame"][i].numpy()
        env._ycb01_gate_frame_pose = frame
        env._ycb01_reset_post_poses = {
            name: layouts[name][i].numpy() for name in rules.YCB01_GATE_BODY_NAMES
        }
        # Supply the same measured poses and reduced contact channels to both checkers.
        env._refresh_object_poses = lambda: None
        env._c04_contact_force = float
        env._ycb01_contact_available = env._ycb01_gate_contact_available = True
        env._ycb01_previous_ball_position = ball[i, :3].numpy().copy()
        env._ycb01_start_side_seen = True
        oracles.append(env)
        rotations.append(rules.quaternion_wxyz_to_matrix(frame[3:]))

    force = torch.zeros(n)
    ball_gate = torch.zeros((n, 2))
    hand_gate = torch.zeros_like(ball_gate)
    for tick in range(20):
        # Rows exercise a full pass, no right-hand contact, a diagonal escape,
        # box contacts, a sustained lift, a toppled box and a fall.
        force.fill_(0.002 if tick == 0 else 0)
        force[1] = 0
        for i, rotation in enumerate(rotations):
            y = (-0.055, 0.018, 0.095)[min(tick, 2)] if i < 4 else -0.055
            if i == 0 and tick > 0:
                y = 0.095
            x = 0.10 if i == 2 and tick >= 2 else 0.0
            z = rules.YCB01_BALL_RADIUS_M + (0.03 if i == 4 else 0)
            world = layouts["gate_frame"][i, :3].numpy() + rotation @ [x, y, z]
            ball[i, :3] = torch.from_numpy(world)
        ball_gate[3, 0] = 0.003 if tick == 2 else 0
        poses[rules.YCB01_LEFT_GATE_NAME][5, 3:] = torch.tensor([0.9, 0.4, 0, 0])
        ball[6, 0] = 0.40
        hand_gate[7, 1] = 0.002 if tick == 0 else 0
        batch.substep(poses, force, ball_gate, hand_gate)
        for i, env in enumerate(oracles):
            env._poses = {key: pose[i].numpy() for key, pose in poses.items()}
            env._ycb01_ball_contact_view = force[i]
            env._ycb01_ball_gate_contact_views = dict(enumerate(ball_gate[i]))
            env._ycb01_hand_gate_contact_views = dict(enumerate(hand_gate[i]))
            env._update_ycb01_events()
            assert batch.center_crossed[i].item() == env._ycb01_center_crossed
            assert batch.full_passed[i].item() == env._ycb01_full_passed
            assert batch.hand_contact_seen[i].item() == env._ycb01_hand_contact_seen
            expected_code = {
                None: 0,
                "ball_lifted_or_thrown": 1,
                "ball_fell_off_table": 2,
                "gate_displaced_or_toppled": 3,
                "ball_or_hand_touched_gate": 4,
            }[env._ycb01_failure_reason]
            assert batch.failure[i].item() == expected_code

        if tick % 4 == 3:
            obs[:, 52:] = ball[:, :3]
            reward, terminated, truncated, success = batch.transition(obs)
            assert success.tolist() == [env._compute_success_now() for env in oracles]
            if sparse_reward:
                torch.testing.assert_close(reward, success.float())
            assert terminated.tolist() == [
                env._compute_success_now() or env._compute_failure() for env in oracles
            ]
    assert success.tolist() == [True, False, False, False, False, False, False, False]
    assert truncated.tolist() == [False, True, True, False, False, False, False, False]
    for env in oracles:
        env.close()
