import json

import numpy as np

from dedalo.algorithms.imitation.dagger import collect_rollouts
from dedalo.algorithms.imitation.dataset import (
    DemoChunk,
    DemoDataset,
    collect_expert_episode,
    collect_expert_maze,
    quantize_observation,
)
from dedalo.algorithms.registry import create_algorithm
from dedalo.models.policy_net import PolicyNet
from dedalo.config.loader import load_config
from dedalo.env.core import MazeEnvCore
from dedalo.env.observation import build_observation
from dedalo.maze.presets import make_preset_maze
from dedalo.maze.solver import ACTIONS
from dedalo.tracking.run_dir import create_run_dir
from dedalo.tracking.tracker import Tracker


def _make_tracker(tmp_path, algo, overrides):
    cfg = load_config(algo, "smoke.yaml", overrides=overrides)
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, algo, cfg.run.tag)
    tracker = Tracker(cfg, run_id, path, root, algo=algo)
    return cfg, tracker, path


def test_expert_labels_never_point_to_a_wall():
    cfg = load_config()
    spec = make_preset_maze(cfg, 13, "hard", seed=0)
    rng = np.random.default_rng(0)
    windows, _vecs, labels, _memories, targets = collect_expert_episode(
        spec, cfg, rng, noise_eps=0.3)
    center = cfg.env.window_radius
    assert labels
    for window, label, target in zip(windows, labels, targets):
        assert target[label] == 1
        assert target.sum() >= 1
        for action in np.flatnonzero(target):
            dr, dc = ACTIONS[action]
            assert window[0, center + dr, center + dc] == 0


def test_dataset_augmentation_and_batches():
    cfg = load_config()
    spec = make_preset_maze(cfg, 9, "hard", seed=1)
    rng = np.random.default_rng(0)
    chunk_no = collect_expert_maze(spec, cfg, rng, 0.0, augment=False)
    rng = np.random.default_rng(0)
    chunk_aug = collect_expert_maze(spec, cfg, rng, 0.0, augment=True)
    assert len(chunk_aug.labels) == 8 * len(chunk_no.labels)
    assert chunk_aug.windows.dtype == np.uint8
    assert chunk_aug.windows.max() <= 255
    assert chunk_aug.memories is not None

    dataset = DemoDataset(cfg.env.window_radius, cfg.obs.version,
                          cfg.obs.memory_radius)
    dataset.add_chunk(chunk_aug)
    assert len(dataset) == len(chunk_aug.labels)
    obs, labels = dataset.sample_batch(32, np.random.default_rng(1))
    assert obs["window"].shape == (32, 3, 7, 7)
    assert obs["window"].dtype == np.float32
    assert obs["vec"].shape == (32, 7)
    assert labels.shape == (32,)
    assert 0.0 <= obs["window"][:, 1].max() <= 1.0
    side = 2 * cfg.obs.memory_radius + 1
    assert obs["memory"].shape == (32, 3, side, side)
    assert 0.0 <= obs["memory"].min() <= obs["memory"].max() <= 1.0

    dataset.truncate(100)
    assert len(dataset) == 100
    dataset.truncate(0)
    assert len(dataset) == 0


def _single_chunk(label: int, value: int = 0) -> DemoChunk:
    windows = np.zeros((1, 3, 7, 7), dtype=np.uint8)
    windows[:, 1] = value
    targets = np.zeros((1, 4), dtype=np.uint8)
    targets[0, label] = 1
    return DemoChunk(windows, np.zeros((1, 7), np.float32),
                     np.array([label], dtype=np.int64), targets=targets)


def test_dataset_weighted_sampling_prefers_recent_chunks():
    dataset = DemoDataset(3, obs_version=1)
    dataset.add_chunk(_single_chunk(0))
    dataset.add_chunk(_single_chunk(1))
    obs, labels = dataset.sample_batch(64, np.random.default_rng(0),
                                       chunk_weights=np.array([0.0, 1.0]))
    assert obs["window"].shape == (64, 3, 7, 7)
    assert np.all(labels == 1)


def test_dagger_rollouts_have_soft_targets_and_agreement():
    cfg = load_config("dagger", "smoke.yaml")
    spec = make_preset_maze(cfg, 9, "hard", seed=0)
    policy = PolicyNet("tiny", cfg.env.window_radius, action_masking=True,
                       obs_version=cfg.obs.version,
                       memory_radius=cfg.obs.memory_radius)
    chunks, successes, steps, agreement = collect_rollouts(
        policy, [spec], beta=1.0, cfg=cfg, rng=np.random.default_rng(0),
        steps_factor=cfg.env.steps_factor)
    chunk = chunks[0]
    assert steps > 0 and len(successes) == 1
    assert chunk.targets is not None
    assert np.all(chunk.targets.sum(axis=1) >= 1)
    assert np.all(chunk.targets[np.arange(len(chunk.labels)),
                                chunk.labels] == 1)
    assert 0.0 <= agreement <= 1.0


def test_quantize_observation_roundtrip():
    grid = np.ones((7, 7), dtype=np.int8)
    grid[1:6, 1:6] = 0
    core = MazeEnvCore(grid, (1, 1), (5, 5), 100)
    obs = build_observation(core, 3, 2, 5)
    window, vec, memory = quantize_observation(obs)
    assert window.dtype == np.uint8
    assert window[0, 3, 3] == 0  # centro livre
    assert vec.shape == (7,)
    assert memory is not None and memory.dtype == np.uint8
    assert memory.shape == (3, 11, 11)


def test_bc_smoke(tmp_path):
    cfg, tracker, path = _make_tracker(tmp_path, "bc", [
        "algo.bc.n_mazes=6", "algo.bc.epochs=1", "algo.bc.batch_size=16",
        "maze.train_sizes=[7, 9]", "algo.bc.augment=true",
    ])
    algo = create_algorithm("bc", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")
    assert (path / "models" / "final.pt").is_file()
    assert (path / "models" / "ckpt_p000.pt").is_file()
    records = [json.loads(line) for line in
               (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rows = [r for r in records if r["kind"] == "train"]
    assert len(train_rows) == 1
    assert {"epoch", "loss", "action_acc", "samples_seen"} <= set(train_rows[0])
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_params"] > 0
    assert manifest["samples_total"] == manifest["expert_queries_total"]


def test_bc_stops_gracefully_with_tiny_time_budget(tmp_path):
    cfg, tracker, path = _make_tracker(tmp_path, "bc", [
        "algo.bc.n_mazes=4", "algo.bc.epochs=1", "algo.bc.batch_size=8",
        "maze.train_sizes=[7]", "train.time_budget_s=0.0001",
    ])
    algo = create_algorithm("bc", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stop_reason"] == "time_budget"
    assert manifest["epochs_completed"] == 0
    assert (path / "models" / "final.pt").is_file()


def test_dagger_smoke(tmp_path):
    cfg, tracker, path = _make_tracker(tmp_path, "dagger", [
        "algo.dagger.init_bc_mazes=3", "algo.dagger.init_bc_epochs=1",
        "algo.dagger.iterations=2", "algo.dagger.episodes_per_iter=3",
        "algo.dagger.epochs_per_iter=1", "algo.dagger.batch_size=16",
        "maze.train_sizes=[7, 9]",
    ])
    algo = create_algorithm("dagger", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")
    assert (path / "models" / "final.pt").is_file()
    records = [json.loads(line) for line in
               (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rows = [r for r in records if r["kind"] == "train"]
    assert len(train_rows) == 2
    last = train_rows[-1]
    assert {"iteration", "beta", "rollout_success", "buffer_size", "loss",
            "action_acc", "expert_queries"} <= set(last)
    assert last["expert_queries"] > 0
    assert last["buffer_size"] > 0
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["env_steps_total"] > 0


def test_dagger_allows_disabling_validation(tmp_path):
    cfg, tracker, path = _make_tracker(tmp_path, "dagger", [
        "algo.dagger.init_bc_mazes=2", "algo.dagger.init_bc_epochs=1",
        "algo.dagger.iterations=1", "algo.dagger.episodes_per_iter=2",
        "algo.dagger.epochs_per_iter=1", "algo.dagger.batch_size=8",
        "algo.dagger.val_every_iteration=0", "maze.train_sizes=[7]",
    ])
    algo = create_algorithm("dagger", cfg, tracker, np.random.default_rng(0))
    algo.train()
    assert (path / "models" / "final.pt").is_file()
