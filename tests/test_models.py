import numpy as np
import pytest
import torch

from dedalo.models.checkpoint import load_checkpoint, save_checkpoint
from dedalo.models.policy_net import PolicyNet
from dedalo.models.presets import PRESETS


def _obs(n=2, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "window": rng.random((n, 3, 7, 7), dtype=np.float32),
        "vec": rng.standard_normal((n, 7)).astype(np.float32),
    }


def test_parameter_counts_in_expected_order_of_magnitude():
    ranges = {"tiny": (8_000, 25_000), "small": (40_000, 80_000),
              "medium": (150_000, 300_000)}
    for name, (low, high) in ranges.items():
        policy = PolicyNet(name)
        count = policy.n_params()
        assert low <= count <= high, (name, count)
    assert set(PRESETS) == {"tiny", "small", "medium"}


def test_act_batched_and_single():
    policy = PolicyNet("tiny")
    obs = _obs()
    actions = policy.act(obs)
    assert actions.shape == (2,)
    assert all(0 <= int(a) < 4 for a in actions)
    single = {"window": obs["window"][0], "vec": obs["vec"][0]}
    action = policy.act(single)
    assert isinstance(action, int)
    assert action == int(actions[0])


def test_checkpoint_roundtrip(tmp_path):
    policy = PolicyNet("small", with_value=True)
    obs = _obs(3)
    with torch.no_grad():
        logits, value = policy(
            torch.from_numpy(obs["window"]), torch.from_numpy(obs["vec"]))
    meta = {"algo": "bc", "step": 10, "val_metrics": {"val_success_overall": 0.5},
            "config_hash": "abc"}
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, policy, meta)
    loaded, loaded_meta = load_checkpoint(path)
    assert loaded_meta == meta
    assert loaded.n_params() == policy.n_params()
    with torch.no_grad():
        logits2, value2 = loaded(
            torch.from_numpy(obs["window"]), torch.from_numpy(obs["vec"]))
    assert torch.allclose(logits, logits2, atol=1e-6)
    assert torch.allclose(value, value2, atol=1e-6)
    assert loaded.arch() == policy.arch()
    assert loaded.arch()["with_value"] is True


def test_no_value_head_for_behavioral_policies():
    policy = PolicyNet("tiny")
    logits, value = policy(torch.zeros(1, 3, 7, 7), torch.zeros(1, 7))
    assert logits.shape == (1, 4)
    assert value is None
