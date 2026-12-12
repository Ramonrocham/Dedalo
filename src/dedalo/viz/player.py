"""Comando `watch`: reproduz um agente treinado em uma janela pygame."""

import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from dedalo.config.loader import load_saved_config
from dedalo.evaluation.evaluator import best_checkpoint
from dedalo.maze.presets import make_preset_maze
from dedalo.models.checkpoint import load_checkpoint
from dedalo.tracking.run_dir import resolve_run
from dedalo.viz.maze_renderer import MazeRenderer
from dedalo.viz.recorder import write_animation
from dedalo.viz.session import EpisodeSession
from dedalo.viz.theme import next_theme


def _checkpoint(run_path: Path, name: str) -> Path:
    candidate = run_path / "models" / f"{name}.pt"
    if candidate.is_file():
        return candidate
    if name == "best":
        return best_checkpoint(run_path)
    raise FileNotFoundError(f"Checkpoint não encontrado: {candidate}")


def watch_run(args) -> int:
    root = Path.cwd() / "runs"
    run_path = resolve_run(root, args.run)
    cfg = load_saved_config(run_path / "config.yaml")
    policy, _ = load_checkpoint(_checkpoint(run_path, args.model))
    theme = args.theme or cfg.viz.theme
    size = args.size or max(cfg.maze.train_sizes)
    preset = args.preset or "hard"
    rng = np.random.default_rng(args.seed if args.seed is not None else None)
    renderer = MazeRenderer(theme, 900, 700)
    pygame.init()
    screen = pygame.display.set_mode((renderer.width, renderer.height))
    pygame.display.set_caption(f"Dédalo — {run_path.name}")
    clock = pygame.time.Clock()
    show_window = False
    paused = False
    speed = max(1.0, float(args.speed))
    record_frames = []
    recording = bool(args.record)
    session = _new_session(cfg, policy, size, preset, rng)
    finished_at = None

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_v:
                    show_window = not show_window
                elif event.key == pygame.K_t:
                    theme = next_theme(theme)
                    renderer.theme_name = theme
                elif event.key == pygame.K_r:
                    session.restart()
                    finished_at = None
                elif event.key == pygame.K_n:
                    session = _new_session(cfg, policy, size, preset, rng)
                    finished_at = None
                elif event.key == pygame.K_RIGHT:
                    speed = min(240.0, speed * 1.5)
                elif event.key == pygame.K_LEFT:
                    speed = max(0.5, speed / 1.5)

        if not paused and not session.core.done:
            session._accumulator = getattr(session, "_accumulator", 0.0) + dt * speed
            steps = 0
            while session._accumulator >= 1.0 and not session.core.done and steps < 80:
                session.step()
                session._accumulator -= 1.0
                steps += 1
        if session.core.done:
            finished_at = finished_at or time.perf_counter()
            if time.perf_counter() - finished_at > 1.4:
                if recording and record_frames:
                    write_animation(record_frames, args.record, fps=30)
                    record_frames = []
                    recording = False
                    print(f"Gravação salva em {args.record}")
                session = _new_session(cfg, policy, size, preset, rng)
                finished_at = None

        _draw(renderer, screen, session, cfg, show_window, run_path.name,
              speed, paused)
        if recording:
            record_frames.append(MazeRenderer.to_array(screen))

    if recording and record_frames:
        write_animation(record_frames, args.record, fps=30)
    pygame.quit()
    return 0


def _new_session(cfg, policy, size, preset, rng) -> EpisodeSession:
    seed = int(rng.integers(0, 2**31 - 1))
    spec = make_preset_maze(cfg, size, preset, seed)
    session = EpisodeSession(spec, cfg, policy)
    session._accumulator = 0.0
    return session


def _draw(renderer, screen, session, cfg, show_window, run_name, speed,
          paused) -> None:
    renderer.draw(screen, session.spec, session.core, show_window=show_window,
                  pulse=time.perf_counter(), radius=cfg.env.window_radius)
    core = session.core
    ratio = core.steps / max(session.optimal, 1)
    state = "sucesso" if core.success else ("timeout" if core.truncated else "jogando")
    lines = [
        f"passos {core.steps} | ótimo {session.optimal} | razão {ratio:.2f} | "
        f"revisitas {core.revisit_steps} | velocidade {speed:.1f}",
        f"estado {state} | tamanho {session.spec.size} | preset "
        f"{session.spec.preset} | {'pausado' if paused else 'rodando'}",
        f"becos {session.structural['dead_end_density']:.2f} | "
        f"ciclos {session.structural['loop_count']} | "
        f"armadilha {session.structural['trap_score']:.2f}",
    ]
    renderer.draw_footer(screen, lines, run_name)
    pygame.display.flip()
