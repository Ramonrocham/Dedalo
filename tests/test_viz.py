import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

from dedalo.config.loader import load_config
from dedalo.maze.presets import make_preset_maze
from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.run_dir import create_run_dir
from dedalo.tracking.tracker import Tracker
from dedalo.viz.record_command import record_command
from dedalo.viz.recorder import render_episode, write_animation
from dedalo.viz.timeline import render_timeline, write_timeline
from dedalo.viz.live_view import (
    _elapsed_s,
    _progress_text,
    demo_sizes,
    latest_validation,
    read_metrics,
)


def test_render_episode_and_gif(tmp_path):
    cfg = load_config()
    spec = make_preset_maze(cfg, 7, "hard", 7)
    policy = PolicyNet("tiny")
    frames, summary = render_episode(spec, policy, cfg, "neon", 240, 220, 30)
    assert frames and frames[0].shape == (220, 240, 3)
    assert {"success", "steps", "optimal", "truncated"} <= set(summary)
    path = write_animation(frames, tmp_path / "episode.gif", fps=12)
    assert path.is_file() and path.stat().st_size > 0


def test_timeline_composes_checkpoints(tmp_path):
    cfg = load_config()
    spec = make_preset_maze(cfg, 7, "hard", 11)
    frames, summaries = render_timeline(
        spec, [PolicyNet("tiny"), PolicyNet("tiny")], cfg,
        ["p000", "p100"], "terminal", 140, 150, 20)
    assert frames and frames[0].shape[1] == 280
    assert [item["success"] for item in summaries] == [False, False]
    write_timeline(frames, tmp_path / "timeline.gif",
                   tmp_path / "timeline.png")
    assert (tmp_path / "timeline.gif").is_file()
    assert (tmp_path / "timeline.png").is_file()


def test_record_command_quick(tmp_path, monkeypatch):
    cfg = load_config("bc", "smoke.yaml", overrides=["run.tag=record"])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, "bc", cfg.run.tag)
    tracker = Tracker(cfg, run_id, path, root, algo="bc")
    tracker.save_checkpoint(PolicyNet("tiny"), "final")
    tracker.finish("completed")
    monkeypatch.chdir(tmp_path)
    assert record_command(run_id, quick=True) == 0
    assert (path / "replays" / "solve_easy_small.gif").is_file()
    assert (path / "replays" / "solve_hard_train_size.gif").is_file()


def test_live_view_helpers(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        '{"kind": "train", "train_success": 0.2}\n'
        '{"kind": "val", "val_success_by_size": {"11": 0.5}}\n'
        '{"kind": "train", "train_success": 0.7}\n',
        encoding="utf-8")
    records = read_metrics(metrics)
    assert len(records) == 3 and records[-1]["train_success"] == 0.7
    assert latest_validation(records)["val_success_by_size"] == {"11": 0.5}
    assert read_metrics(tmp_path / "missing.jsonl") == []
    cfg = load_config()
    train_size, unseen = demo_sizes(cfg)
    assert train_size == max(cfg.maze.train_sizes)
    assert unseen > train_size and unseen % 2 == 1
    assert _progress_text([{"kind": "train", "generation": 3}]) == "generation 3"
    assert _elapsed_s({"duration_s": 12.5}) == 12.5


def test_compare_side_by_side_uses_same_maze(tmp_path):
    from dedalo.reporting.compare import write_side_by_side
    from dedalo.tracking.run_dir import create_run_dir
    from dedalo.tracking.tracker import Tracker

    cfg = load_config("bc", "smoke.yaml", overrides=["run.tag=cmp"])
    root = tmp_path / "runs"
    runs = []
    for algo in ("bc", "dagger"):
        run_id, path = create_run_dir(root, algo, "cmp")
        tracker = Tracker(cfg, run_id, path, root, algo=algo)
        tracker.save_checkpoint(PolicyNet(cfg.model.preset), "best")
        runs.append({"run_id": run_id, "algo": algo})
    gif = write_side_by_side(runs, root, tmp_path / "side_by_side.gif")
    assert gif is not None and gif.is_file() and gif.stat().st_size > 0
    assert (tmp_path / "side_by_side.png").is_file()


def test_record_plan_uses_largest_solved_benchmark_size():
    from dedalo.viz.record_command import _plan

    cfg = load_config()
    cells = [{"size": 21, "success": 0.0}, {"size": 31, "success": 0.3},
             {"size": 41, "success": 0.1}, {"size": 61, "success": 0.0}]
    plan = {name: size for name, size, _, _ in _plan(cfg, False, cells)}
    assert plan["solve_unseen_large.gif"] == 41
    assert plan["solve_largest_benchmark.gif"] == 61
    empty = {name: size for name, size, _, _ in _plan(cfg, False, [])}
    assert empty["solve_largest_benchmark.gif"] == 61
