import json

from dedalo.config.loader import load_config
from dedalo.reporting.compare import compare_command
from dedalo.reporting.posts import posts_command
from dedalo.reporting.summary import build_summary, report_command
from dedalo.tracking.run_dir import create_run_dir
from dedalo.tracking.tracker import Tracker


def _make_run(tmp_path, algo, tag, success, max_size):
    cfg = load_config(algo, "smoke.yaml", overrides=[f"run.tag={tag}",
                                                     "validation.every=10"])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, algo, tag)
    tracker = Tracker(cfg, run_id, path, root, algo=algo)
    tracker.set_manifest(env_steps_total=1000, samples_total=1000,
                         expert_queries_total=100 if algo == "bc" else 0)
    tracker.finish("completed", final_success=success)
    cells = []
    for size in (7, 11, 21):
        value = success if size <= max_size else max(0.0, success - 0.2)
        cells.append({"size": size, "preset": "hard", "n": 10,
                      "success": value, "ci_low": max(0.0, value - 0.1),
                      "ci_high": min(1.0, value + 0.1), "spl": value,
                      "path_ratio": 1.0 if value > 0 else None,
                      "path_ratio_median": 1.0 if value > 0 else None,
                      "timeout_rate": 1.0 - value, "revisit_ratio": 0.1})
    eval_summary = {
        "suite": "benchmark_v1", "benchmark_version": 1, "quick": True,
        "n_episodes": 30, "cells": cells,
        "generalization": {"success_train_range": success,
                           "success_unseen_larger": 0.0,
                           "success_unseen_smaller": success,
                           "generalization_gap": success,
                           "max_size_90": {"hard": max_size if success >= 0.9 else None},
                           "max_size_50": {"hard": max_size}},
        "failures": {"loop": 0.5, "dead_end_trap": 0.25, "wandering": 0.25},
    }
    (path / "eval" / "final_summary.json").write_text(
        json.dumps(eval_summary), encoding="utf-8")
    (path / "metrics.jsonl").write_text(
        json.dumps({"kind": "val", "step": 100, "t": 1.0,
                    "val_success_overall": success}) + "\n",
        encoding="utf-8")
    (path / "replays").mkdir(exist_ok=True)
    (path / "replays" / "solve_easy_small.gif").write_bytes(b"GIF89a")
    return run_id, path


def test_summary_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_id, path = _make_run(tmp_path, "bc", "summary", 0.9, 21)
    summary = build_summary(path)
    assert summary["algo"] == "bc"
    assert summary["cost"]["env_steps"] == 1000
    assert summary["benchmark"]["benchmark_version"] == 1
    assert summary["learning_curve"][0]["val_success"] == 0.9
    assert report_command(run_id) == 0
    text = (path / "summary.md").read_text(encoding="utf-8")
    assert "max_size_90" in text and "hard" in text
    assert (path / "summary_posts.json").is_file()
    assert (path / "plots" / "heatmap.png").is_file()


def test_compare_rejects_mixed_benchmark_versions(tmp_path, monkeypatch):
    import pytest

    monkeypatch.chdir(tmp_path)
    first, _ = _make_run(tmp_path, "bc", "versions", 0.9, 21)
    second, path = _make_run(tmp_path, "dagger", "versions", 0.7, 11)
    summary = json.loads((path / "eval" / "final_summary.json").read_text(
        encoding="utf-8"))
    summary["benchmark_version"] = 2
    (path / "eval" / "final_summary.json").write_text(
        json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="versões diferentes"):
        compare_command([first, second], str(tmp_path / "bad"))


def test_compare_and_posts_require_same_benchmark(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first, _ = _make_run(tmp_path, "bc", "cmp", 0.9, 21)
    second, _ = _make_run(tmp_path, "dagger", "cmp", 0.7, 11)
    assert compare_command([first, second], str(tmp_path / "cmp")) == 0
    payload = json.loads((tmp_path / "cmp" / "comparison.json").read_text(
        encoding="utf-8"))
    assert payload["benchmark_version"] == 1
    assert len(payload["runs"]) == 2
    assert posts_command([first, second], str(tmp_path / "posts")) == 0
    out = tmp_path / "posts"
    facts = (out / "facts.md").read_text(encoding="utf-8")
    assert "Fonte:" in facts and "benchmark.cells" in facts
    assert f"`runs/{first}/summary_posts.json`" in facts
    assert f"`runs/{second}/summary_posts.json`" in facts
    assert "`runs/bc/" not in facts and "`runs/dagger/" not in facts
    assert (out / "README.txt").is_file()
    assert (out / "configs" / f"{first}.yaml").is_file()
    assert (out / "summaries" / f"{second}.json").is_file()
    assert (out / "media" / f"{first}_solve_easy_small.gif").is_file()


def test_compare_aggregates_seeds_and_flags_inconclusive(tmp_path, monkeypatch):
    import pytest

    monkeypatch.chdir(tmp_path)
    first, _ = _make_run(tmp_path, "bc", "exp_s0", 0.8, 21)
    second, _ = _make_run(tmp_path, "bc", "exp_s1", 0.9, 21)
    third, _ = _make_run(tmp_path, "dagger", "exp_s0", 0.5, 21)
    out = tmp_path / "agg"
    assert compare_command([first, second, third], str(out)) == 0
    payload = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    groups = {(group["algo"], group["tag"]): group
              for group in payload["aggregates"]["groups"]}
    assert groups[("bc", "exp")]["n"] == 2
    assert groups[("bc", "exp")]["mean"] == pytest.approx(0.85)
    assert groups[("dagger", "exp")]["n"] == 1
    assert any(item["inconclusive"]
               for item in payload["aggregates"]["comparisons"])
    text = (out / "comparison.md").read_text(encoding="utf-8")
    assert "inconclusivo" in text and "Agregado por grupo" in text
