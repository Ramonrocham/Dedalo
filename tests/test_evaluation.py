import json

import numpy as np
import pytest

from dedalo.config.loader import load_config
from dedalo.env.batch_runner import EpisodeRecord
from dedalo.evaluation.aggregate import (
    aggregate_by_cell,
    generalization,
    wilson_interval,
)
from dedalo.evaluation.evaluator import (
    ExpertPolicy,
    evaluate_policy,
    evaluate_run,
    make_validation_fn,
    validation_metrics,
)
from dedalo.evaluation.episode_metrics import records_to_rows
from dedalo.evaluation.failure_analysis import (
    classify_failure,
    failure_distribution,
)
from dedalo.evaluation.suites import get_suite, suite_episodes_named
from dedalo.maze.presets import make_preset_maze
from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.run_dir import create_run_dir
from dedalo.tracking.tracker import Tracker


def test_wilson_interval_known_values():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert 0.2 < high < 0.35
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_suites_are_deterministic_and_disjoint():
    cfg = load_config()
    val = suite_episodes_named(cfg, "val_v1")
    val2 = suite_episodes_named(cfg, "val_v1")
    assert len(val) == 3 * 2 * 40
    assert [s.seed for s in val] == [s.seed for s in val2]
    for a, b in zip(val, val2):
        assert np.array_equal(a.grid, b.grid)
    bench = suite_episodes_named(cfg, "benchmark_v1", quick=True)
    assert len(bench) == 7 * 3 * 20
    val_seeds = {s.seed for s in val}
    bench_seeds = {s.seed for s in bench}
    assert not (val_seeds & bench_seeds)
    assert get_suite("benchmark_v1").version == 1


def _row(size, preset, success, timeout=False, spl=None, ratio=None,
         revisit=0.0):
    return {"size": size, "preset": preset, "success": success,
            "timeout": timeout, "spl": (1.0 if success else 0.0) if spl is None else spl,
            "path_ratio": (1.0 if success else None) if ratio is None else ratio,
            "revisit_ratio": revisit}


def test_aggregation_and_generalization():
    rows = [_row(7, "hard", True), _row(7, "hard", False, timeout=True),
            _row(11, "hard", True), _row(11, "hard", True),
            _row(21, "hard", True), _row(21, "hard", False, timeout=True),
            _row(41, "hard", False, timeout=True),
            _row(11, "easy", True), _row(11, "easy", True)]
    cells = aggregate_by_cell(rows)
    hard = {c["size"]: c for c in cells if c["preset"] == "hard"}
    assert hard[7]["n"] == 2 and hard[7]["success"] == 0.5
    assert hard[7]["timeout_rate"] == 0.5
    gen = generalization(rows, [11, 21])
    assert gen["success_train_range"] == pytest.approx(5 / 6)
    assert gen["success_unseen_larger"] == 0.0
    assert gen["success_unseen_smaller"] == 0.5
    assert gen["generalization_gap"] == pytest.approx(5 / 6)
    assert gen["max_size_50"]["hard"] == 21
    assert gen["max_size_90"]["hard"] == 11


def _record(success, truncated=False, dead_ends=0, path=None):
    return EpisodeRecord(
        size=9, preset="hard", seed=1, algorithm="dfs", success=success,
        steps=len(path or [(1, 1)]), truncated=truncated, optimal_length=10,
        start_dist=10, wall_bumps=0, revisit_steps=0, dead_end_entries=dead_ends,
        best_dist=2, inference_ms=1.0, path=path or [(1, 1)],
        structural={"size": 9})


def test_failure_classification():
    loop = _record(False, True, 2, [(1, 1)] * 6)
    trap = _record(False, True, 3, [(1, 1), (1, 2), (1, 3)])
    wander = _record(False, True, 0, [(1, 1), (1, 2)])
    ok = _record(True, False, 0, [(1, 1), (1, 2)])
    assert classify_failure(loop) == "loop"
    assert classify_failure(trap) == "dead_end_trap"
    assert classify_failure(wander) == "wandering"
    assert classify_failure(ok) is None
    dist = failure_distribution([loop, trap, wander, ok])
    assert dist["loop"] == pytest.approx(1 / 3)
    empty = failure_distribution([ok])
    assert sum(empty.values()) == 0.0
    stuck = _record(False, True, 0, [(1, 1)])
    stuck.wall_bumps = int(0.8 * stuck.steps) or 1
    assert classify_failure(stuck) == "wall_stuck"


def test_expert_reaches_goal_and_random_does_not_crash():
    cfg = load_config()
    episodes = [make_preset_maze(cfg, size, preset, seed)
                for size in (7, 9) for preset in ("medium", "hard")
                for seed in (0, 1, 2)]
    records = evaluate_policy(ExpertPolicy(), episodes, cfg)
    assert all(r.success for r in records)
    assert all(r.steps == r.optimal_length for r in records)
    rows = records_to_rows(records)
    metrics = validation_metrics(rows)
    assert metrics["val_success_overall"] == 1.0

    random_policy = PolicyNet("tiny")
    random_records = evaluate_policy(random_policy, episodes[:2], cfg)
    assert len(random_records) == 2


def test_validation_fn_writes_jsonl(tmp_path):
    cfg = load_config("bc", "smoke.yaml")
    out = tmp_path / "eval" / "validation.jsonl"
    fn = make_validation_fn(cfg, "val_v1", out)
    metrics = fn(PolicyNet("tiny"))
    assert {"val_success_overall", "val_success_by_size",
            "val_success_by_preset", "val_spl", "val_path_ratio",
            "val_bump_rate", "val_loop_rate"} <= set(metrics)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["suite"] == "val_v1" and record["n"] == 240


def test_evaluate_run_writes_files(tmp_path):
    cfg = load_config("bc", overrides=["run.tag=evaltest"])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, "bc", "evaltest")
    tracker = Tracker(cfg, run_id, path, root, algo="bc")
    tracker.set_manifest(n_params=100)
    tracker.save_checkpoint(PolicyNet("tiny"), "final")
    tracker.finish("completed")

    summary = evaluate_run(run_id, "val_v1", quick=True, runs_root=root)
    assert (path / "eval" / "final_episodes.csv").is_file()
    assert (path / "eval" / "final_by_cell.csv").is_file()
    assert (path / "eval" / "final_summary.json").is_file()
    assert (path / "eval" / "meta.json").is_file()
    assert summary["suite"] == "val_v1" and summary["quick"] is True
    assert set(summary["modes"]) == {"deterministic", "sampled"}
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["benchmark_version"] == 1
