"""Renderização offscreen de episódios para GIF/MP4, sem abrir janela."""

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from dedalo.viz.maze_renderer import MazeRenderer
from dedalo.viz.session import EpisodeSession
from dedalo.viz.theme import get_theme


def render_episode(spec, policy, cfg, theme: str = "neon", width: int = 760,
                   height: int = 620, max_frames: int = 280,
                   show_window: bool = False):
    """Retorna (frames, resumo) para um episódio completo."""
    pygame.font.init()
    renderer = MazeRenderer(theme, width, height, hud_height=74)
    surface = pygame.Surface((width, height))
    session = EpisodeSession(spec, cfg, policy)
    stride = max(1, int(session.core.max_steps // max(max_frames, 2)))
    frames = []
    frame_index = 0
    while True:
        renderer.draw(surface, spec, session.core, show_window=show_window,
                      pulse=frame_index, radius=cfg.env.window_radius)
        _footer(renderer, surface, session, cfg)
        if frame_index % stride == 0:
            frames.append(MazeRenderer.to_array(surface))
        if not session.step():
            break
        frame_index += 1
    renderer.draw(surface, spec, session.core, show_window=show_window,
                  pulse=frame_index, radius=cfg.env.window_radius)
    _footer(renderer, surface, session, cfg)
    frames.append(MazeRenderer.to_array(surface))
    summary = {
        "success": session.core.success,
        "steps": session.core.steps,
        "optimal": session.optimal,
        "truncated": session.core.truncated,
    }
    return frames, summary


def _footer(renderer, surface, session, cfg) -> None:
    core = session.core
    ratio = core.steps / max(session.optimal, 1)
    state = "sucesso" if core.success else ("timeout" if core.truncated else "jogando")
    title = f"{session.spec.preset or '?'} {session.spec.size}x{session.spec.size}"
    lines = [
        f"passos {core.steps} | ótimo {session.optimal} | razão {ratio:.2f} | "
        f"revisitas {core.revisit_steps}",
        f"estado {state} | seed {session.spec.seed} | agente {cfg.model.preset}",
    ]
    renderer.draw_footer(surface, lines, title)


def write_animation(frames, path: str | Path, fps: int = 18) -> Path:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps)
    return path


def render_and_write(spec, policy, cfg, path: str | Path, theme: str = "neon",
                     width: int = 760, height: int = 620,
                     max_frames: int = 280) -> dict:
    frames, summary = render_episode(spec, policy, cfg, theme, width,
                                     height, max_frames)
    write_animation(frames, path)
    return summary


def draw_title_bar(width: int, height: int, text: str, theme: str):
    pygame.font.init()
    palette = get_theme(theme)
    surface = pygame.Surface((width, height))
    surface.fill(palette.panel)
    font = pygame.font.SysFont("consolas", 16)
    surface.blit(font.render(text, True, palette.text), (10, (height - 18) // 2))
    return surface
