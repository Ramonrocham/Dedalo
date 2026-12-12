"""Janela ao vivo: lê métricas e o checkpoint live de uma run em andamento."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from dedalo.config.loader import load_saved_config
from dedalo.maze.presets import make_preset_maze
from dedalo.models.checkpoint import load_checkpoint
from dedalo.tracking.run_dir import resolve_run
from dedalo.viz.charts_panel import draw_panel
from dedalo.viz.maze_renderer import MazeRenderer
from dedalo.viz.session import EpisodeSession
from dedalo.viz.theme import get_theme, next_theme

READ_EVERY_S = 0.6
DEMO_STEPS_PER_S = 10.0


def read_metrics(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def latest_validation(records: list[dict]) -> dict:
    for record in reversed(records):
        if record.get("kind") == "val" and "val_success_by_size" in record:
            return record
    return {}


def demo_sizes(cfg) -> tuple[int, int]:
    train_size = max(cfg.maze.train_sizes)
    unseen = train_size + 10
    if unseen % 2 == 0:
        unseen += 1
    return train_size, unseen


def watch_train(run: str) -> int:
    root = Path.cwd() / "runs"
    run_path = resolve_run(root, run)
    cfg = load_saved_config(run_path / "config.yaml")
    pygame.init()
    left_w, left_h = 640, 720
    panel_w = 340
    screen = pygame.display.set_mode((left_w + panel_w, left_h))
    pygame.display.set_caption(f"Dédalo ao vivo — {run_path.name}")
    clock = pygame.time.Clock()
    renderer = MazeRenderer(cfg.viz.theme, left_w, left_h, hud_height=76)
    surface = pygame.Surface((left_w, left_h))
    theme = cfg.viz.theme
    records = read_metrics(run_path / "metrics.jsonl")
    manifest = _read_manifest(run_path / "manifest.json")
    policy, policy_mtime = _load_live(run_path)
    session = None
    paused = False
    last_read = 0.0
    last_step = time.perf_counter()
    train_size, unseen_size = demo_sizes(cfg)
    use_unseen = False
    running = True
    while running:
        now = time.perf_counter()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_t:
                    theme = next_theme(theme)
                    renderer.theme_name = theme
        if now - last_read > READ_EVERY_S:
            last_read = now
            records = read_metrics(run_path / "metrics.jsonl")
            manifest = _read_manifest(run_path / "manifest.json")
            new_policy, new_mtime = _load_live(run_path, policy_mtime)
            if new_policy is not policy:
                session = None
            policy, policy_mtime = new_policy, new_mtime
        if session is None and policy is not None:
            size = unseen_size if use_unseen else train_size
            spec = make_preset_maze(cfg, size, "hard", _next_seed())
            session = EpisodeSession(spec, cfg, policy)
            use_unseen = not use_unseen
        if session is not None and not paused and now - last_step >= 1.0 / DEMO_STEPS_PER_S:
            last_step = now
            if session.core.done:
                size = unseen_size if use_unseen else train_size
                spec = make_preset_maze(cfg, size, "hard", _next_seed())
                session = EpisodeSession(spec, cfg, policy)
                use_unseen = not use_unseen
            else:
                session.step()
        _draw(screen, surface, renderer, session, records, manifest, theme,
              run_path.name, paused, cfg.env.window_radius)
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()
    return 0


def _next_seed() -> int:
    return int(time.time_ns() % (2**31 - 1))


def _read_manifest(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _load_live(run_path: Path, previous_mtime: float = -1.0):
    models = run_path / "models"
    candidates = [path for path in (models / "live.pt", models / "final.pt",
                                    models / "best.pt") if path.is_file()]
    if not candidates:
        return None, previous_mtime
    path = max(candidates, key=lambda candidate: candidate.stat().st_mtime)
    mtime = path.stat().st_mtime
    if mtime == previous_mtime and _load_live.cached_path == path:
        return _load_live.cached, previous_mtime
    try:
        policy, _ = load_checkpoint(path)
    except (RuntimeError, ValueError, OSError):
        return _load_live.cached, previous_mtime
    _load_live.cached = policy
    _load_live.cached_path = path
    return policy, mtime


_load_live.cached = None
_load_live.cached_path = None


def _draw(screen, surface, renderer, session, records, manifest, theme, run_name,
          paused, radius) -> None:
    palette = get_theme(theme)
    screen.fill(palette.bg)
    if session is not None:
        renderer.draw(surface, session.spec, session.core,
                      pulse=time.perf_counter(), radius=radius)
        core = session.core
        ratio = core.steps / max(session.optimal, 1)
        state = "sucesso" if core.success else (
            "timeout" if core.truncated else ("pausado" if paused else "jogando"))
        lines = [
            f"demo {session.spec.size}x{session.spec.size} | passos {core.steps} "
            f"| razão {ratio:.2f} | {state}",
            f"run {manifest.get('status', '?')} | {run_name}",
        ]
        renderer.draw_footer(surface, lines, session.spec.preset)
    screen.blit(surface, (0, 0))
    panel_rect = pygame.Rect(650, 12, 326, 690)
    title = f"{manifest.get('algo', '?')} | {manifest.get('status', '?')}"
    draw_panel(screen, panel_rect, records, manifest.get("algo", ""),
               title, theme)
    _draw_counters(screen, panel_rect, records, manifest, theme)


def _draw_counters(screen, panel_rect, records, manifest, theme) -> None:
    palette = get_theme(theme)
    font = pygame.font.SysFont("consolas", 13)
    val = latest_validation(records)
    y = panel_rect.bottom - 64
    lines = [
        f"progresso: {_progress_text(records)}",
        f"passos totais: {manifest.get('env_steps_total', 0)}",
        f"duração: {_elapsed_s(manifest):.0f} s",
    ]
    for index, line in enumerate(lines):
        screen.blit(font.render(line, True, palette.muted),
                    (panel_rect.left + 12, panel_rect.bottom - 52 + index * 17))
    if val:
        by_size = val.get("val_success_by_size", {})
        text = "val: " + " | ".join(f"{k}:{v * 100:.0f}%"
                                    for k, v in sorted(by_size.items()))
        screen.blit(font.render(text, True, palette.accent),
                    (panel_rect.left + 12, y))


def _progress_text(records: list[dict]) -> str:
    last = next((record for record in reversed(records)
                 if record.get("kind") == "train"), {})
    for key in ("generation", "iteration", "epoch", "step"):
        if key in last:
            return f"{key} {last[key]}"
    return "—"


def _elapsed_s(manifest: dict) -> float:
    duration = manifest.get("duration_s")
    if duration is not None:
        return float(duration)
    started = manifest.get("started_at")
    if not started:
        return 0.0
    try:
        begin = datetime.fromisoformat(started)
    except ValueError:
        return 0.0
    return (datetime.now(timezone.utc) - begin).total_seconds()
