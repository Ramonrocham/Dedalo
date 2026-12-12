"""Comando `record`: gera os replays padrão de uma run sem abrir janela."""

from pathlib import Path

from dedalo.config.loader import load_saved_config
from dedalo.evaluation.evaluator import best_checkpoint
from dedalo.maze.presets import make_preset_maze
from dedalo.models.checkpoint import load_checkpoint
from dedalo.tracking.run_dir import resolve_run
from dedalo.viz.recorder import render_and_write
from dedalo.viz.timeline import available_checkpoints, render_timeline, write_timeline


def _odd(value: int) -> int:
    return int(value) if int(value) % 2 == 1 else int(value) + 1


def _plan(cfg, quick: bool, cells: list[dict]) -> list[tuple[str, int, str, int]]:
    train_max = max(cfg.maze.train_sizes)
    if quick:
        return [
            ("solve_easy_small.gif", 7, "easy", 101),
            ("solve_hard_train_size.gif", _odd(max(7, train_max)), "hard", 102),
            ("solve_unseen_large.gif", _odd(max(11, train_max + 2)), "hard", 103),
        ]
    sizes = sorted({int(cell["size"]) for cell in cells}) or [61]
    solved = sorted({int(cell["size"]) for cell in cells
                     if float(cell.get("success", 0.0)) > 0.0})
    unseen = next((size for size in reversed(solved) if size > train_max), None)
    if unseen is None:
        unseen = _odd(max(31, train_max + 10))
    return [
        ("solve_easy_small.gif", 11, "easy", 201),
        ("solve_hard_train_size.gif", _odd(train_max), "hard", 202),
        ("solve_unseen_large.gif", _odd(unseen), "hard", 203),
        ("solve_largest_benchmark.gif", _odd(max(sizes)), "hard", 204),
    ]


def _eval_cells(run_path: Path) -> list[dict]:
    path = run_path / "eval" / "final_summary.json"
    if not path.is_file():
        return []
    import json
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    except json.JSONDecodeError:
        return []


def record_command(run: str, quick: bool = False) -> int:
    root = Path.cwd() / "runs"
    run_path = resolve_run(root, run)
    cfg = load_saved_config(run_path / "config.yaml")
    policy, _ = load_checkpoint(best_checkpoint(run_path))
    out_dir = run_path / "replays"
    width, height = (480, 420) if quick else (760, 620)
    max_frames = 120 if quick else 260
    generated = []
    for name, size, preset, seed in _plan(cfg, quick, _eval_cells(run_path)):
        spec = make_preset_maze(cfg, size, preset, seed)
        frames = max_frames if size <= 31 else max(120, max_frames // 2)
        summary = render_and_write(spec, policy, cfg, out_dir / name,
                                   cfg.viz.theme, width, height, frames)
        generated.append((name, summary))
    failure = _record_failure(cfg, policy, out_dir, width, height, max_frames,
                              quick)
    if failure is not None:
        generated.append(failure)
    timeline = _record_timeline(cfg, run_path, out_dir, quick, width, height)
    if timeline is not None:
        generated.append(timeline)
    for name, summary in generated:
        status = "ok" if summary.get("success") else "falha/timeout"
        print(f"{out_dir / name}: {status} ({summary.get('steps')} passos)")
    return 0


def _record_failure(cfg, policy, out_dir, width, height, max_frames, quick):
    attempts = 6 if quick else 10
    for seed in range(300, 300 + attempts):
        size = 9 if quick else _odd(max(21, max(cfg.maze.train_sizes)))
        spec = make_preset_maze(cfg, size, "hard", seed)
        frames, summary = _render(spec, policy, cfg, width, height, max_frames)
        if not summary["success"]:
            from dedalo.viz.recorder import write_animation
            write_animation(frames, out_dir / "failure_example.gif")
            return "failure_example.gif", summary
    return None


def _render(spec, policy, cfg, width, height, max_frames):
    from dedalo.viz.recorder import render_episode
    return render_episode(spec, policy, cfg, cfg.viz.theme, width, height,
                          max_frames)


def _record_timeline(cfg, run_path, out_dir, quick, width, height):
    checkpoints = available_checkpoints(run_path)
    if len(checkpoints) < 2:
        return None
    policies = [load_checkpoint(path)[0] for _, path in checkpoints]
    size = 9 if quick else _odd(max(11, max(cfg.maze.train_sizes)))
    spec = make_preset_maze(cfg, size, "hard", 401)
    frame_w = max(180, width // len(policies))
    frames, summaries = render_timeline(
        spec, policies, cfg,
        [label.replace("ckpt_", "") for label, _ in checkpoints],
        cfg.viz.theme, frame_w, height,
        max_frames=80 if quick else 160)
    write_timeline(frames, out_dir / "timeline.gif", out_dir / "timeline.png")
    final = summaries[-1]
    return "timeline.gif", {"success": final["success"],
                            "steps": final["steps"]}
