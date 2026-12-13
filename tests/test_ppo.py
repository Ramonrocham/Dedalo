import json
import multiprocessing as mp

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from dedalo.algorithms.common import Deadline
from dedalo.algorithms.ppo.ppo_train import entropy_schedule, make_vec_env
from dedalo.algorithms.ppo.sb3_adapter import policy_kwargs
from dedalo.algorithms.ppo.sb3_export import (
    export_policy,
    policy_logits,
    sb3_logits,
)
from dedalo.algorithms.registry import create_algorithm
from dedalo.config.loader import load_config
from dedalo.evaluation.evaluator import make_validation_fn
from dedalo.models.checkpoint import load_checkpoint
from dedalo.tracking.run_dir import create_run_dir
from dedalo.tracking.tracker import Tracker


def _model(cfg):
    stage_value = mp.Value("i", 0, lock=False)
    venv = make_vec_env(cfg, 0, 1, stage_value, cfg.algo["ppo"].gamma)
    model = MaskablePPO(
        "MultiInputPolicy", venv,
        n_steps=32, batch_size=32, n_epochs=1,
        policy_kwargs=policy_kwargs(cfg), seed=0, device="cpu",
    )
    return model, venv


def test_export_matches_sb3_logits():
    cfg = load_config("ppo", "smoke.yaml")
    model, venv = _model(cfg)
    try:
        obs = venv.reset()
        side = 2 * cfg.env.window_radius + 1
        mside = 2 * cfg.obs.memory_radius + 1
        batch = {
            "window": np.random.default_rng(0).random((4, 3, side, side)).astype(np.float32),
            "vec": np.random.default_rng(1).random((4, 7)).astype(np.float32),
            "memory": np.random.default_rng(2).random((4, 3, mside, mside)).astype(np.float32),
            "mask": np.ones((4, 4), dtype=np.float32),
        }
        exported = export_policy(model, cfg)
        expected = sb3_logits(model, batch)
        actual = policy_logits(exported, batch)
        assert torch.allclose(actual, expected, atol=1e-5)
        single = {"window": obs["window"][0], "vec": obs["vec"][0],
                  "memory": obs["memory"][0], "mask": obs["mask"][0]}
        assert exported.act(single, deterministic=True) in (0, 1, 2, 3)
    finally:
        venv.close()


def test_entropy_schedule_interpolates():
    schedule = entropy_schedule(0.01, 0.001)
    assert schedule(1.0) == pytest.approx(0.01)
    assert schedule(0.0) == pytest.approx(0.001)
    assert schedule(0.5) == pytest.approx(0.0055)


def test_maskable_ppo_only_predicts_valid_actions():
    cfg = load_config("ppo", "smoke.yaml")
    model, venv = _model(cfg)
    try:
        obs = venv.reset()
        for _ in range(20):
            masks = get_action_masks(venv)
            actions, _ = model.predict(obs, deterministic=True,
                                       action_masks=masks)
            assert all(masks[i, int(actions[i])]
                       for i in range(len(actions)))
            obs, _, _dones, _infos = venv.step(actions)
    finally:
        venv.close()


def test_deadline_expires_with_virtual_clock():
    now = {"t": 10.0}
    deadline = Deadline(5.0, clock=lambda: now["t"])
    assert not deadline.expired()
    assert deadline.remaining() == pytest.approx(5.0)
    now["t"] = 15.0
    assert deadline.expired()
    assert deadline.remaining() == 0.0
    assert Deadline(0.0).expired() is False


def test_ppo_stops_on_time_budget(tmp_path):
    cfg = load_config("ppo", "smoke.yaml", overrides=[
        "algo.ppo.total_timesteps=256", "algo.ppo.n_envs=1",
        "algo.ppo.n_steps=32", "algo.ppo.batch_size=32",
        "algo.ppo.n_epochs=1", "algo.ppo.log_every_steps=64",
        "validation.every=256", "tracking.checkpoints=1",
        "train.time_budget_s=0.001",
    ])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, "ppo", cfg.run.tag)
    tracker = Tracker(cfg, run_id, path, root, algo="ppo")
    algo = create_algorithm("ppo", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stop_reason"] == "time_budget"
    assert manifest["timesteps_actual"] < 256
    assert (path / "models" / "final.pt").is_file()


def test_ppo_smoke(tmp_path):
    cfg = load_config("ppo", "smoke.yaml", overrides=[
        "algo.ppo.total_timesteps=512", "algo.ppo.n_envs=1",
        "algo.ppo.n_steps=64", "algo.ppo.batch_size=32",
        "algo.ppo.n_epochs=1", "algo.ppo.log_every_steps=128",
        "validation.every=512", "tracking.checkpoints=2",
    ])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, "ppo", cfg.run.tag)
    validation = make_validation_fn(cfg, "val_v1",
                                    path / "eval" / "validation.jsonl")
    tracker = Tracker(cfg, run_id, path, root, algo="ppo",
                      validation_fn=validation)
    algo = create_algorithm("ppo", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")

    assert (path / "models" / "final.pt").is_file()
    assert (path / "models" / "ckpt_p000.pt").is_file()
    assert (path / "models" / "ckpt_p100.pt").is_file()
    rows = [json.loads(line) for line in
            (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    train = [row for row in rows if row["kind"] == "train"]
    assert len(train) >= 2
    expected = {"timesteps", "ep_rew_mean", "ep_len_mean", "train_success",
                "entropy", "approx_kl", "clip_fraction", "explained_variance",
                "policy_loss", "value_loss", "fps"}
    assert expected <= set(train[-1])
    assert any(row["kind"] == "val" for row in rows)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["env_steps_total"] >= 512
    policy, _ = load_checkpoint(path / "models" / "final.pt")
    mside = 2 * cfg.obs.memory_radius + 1
    assert policy.act({"window": np.zeros((3, 7, 7), np.float32),
                       "vec": np.zeros(7, np.float32),
                       "memory": np.zeros((3, mside, mside), np.float32),
                       "mask": np.ones(4, np.float32)}) in (0, 1, 2, 3)
