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
    frames = render_timeline(spec, [PolicyNet("tiny"), PolicyNet("tiny")], cfg,
                             ["p000", "p100"], "terminal", 140, 150, 20)
    assert frames and frames[0].shape[1] == 280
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
