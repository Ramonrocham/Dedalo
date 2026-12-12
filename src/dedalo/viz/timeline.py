"""O mesmo labirinto resolvido por vários checkpoints, lado a lado."""

from pathlib import Path

import pygame

from dedalo.viz.maze_renderer import MazeRenderer
from dedalo.viz.recorder import write_animation
from dedalo.viz.session import EpisodeSession
from dedalo.viz.theme import get_theme


def available_checkpoints(run_path: Path) -> list[tuple[str, Path]]:
    models = Path(run_path) / "models"
    preferred = [f"ckpt_p{pct:03d}.pt" for pct in (0, 25, 50, 75, 100)]
    chosen = [(p.stem, p) for p in (models / name for name in preferred)
              if p.is_file()]
    if len(chosen) >= 2:
        return chosen
    rest = sorted(models.glob("ckpt_p*.pt"))
    return [(path.stem, path) for path in rest]


def _compose(canvas, cells, labels, theme, frame_width, frame_height) -> None:
    palette = get_theme(theme)
    canvas.fill(palette.bg)
    pygame.font.init()
    font = pygame.font.SysFont("consolas", 15)
    for index, (surface, label) in enumerate(zip(cells, labels)):
        x = index * frame_width
        canvas.blit(surface, (x, 28))
        pygame.draw.rect(canvas, palette.grid_line,
                         (x, 0, frame_width, canvas.get_height()), 1)
        text = font.render(label, True, palette.accent)
        canvas.blit(text, (x + 8, 7))


def render_timeline(spec, policies, cfg, labels, theme: str = "neon",
                    frame_width: int = 300, frame_height: int = 320,
                    max_frames: int = 160):
    sessions = [EpisodeSession(spec, cfg, policy) for policy in policies]
    renderers = [MazeRenderer(theme, frame_width, frame_height, hud_height=0)
                 for _ in policies]
    surfaces = [pygame.Surface((frame_width, frame_height))
                for _ in policies]
    canvas = pygame.Surface((frame_width * len(policies), frame_height + 28))
    stride = max(1, int(sessions[0].core.max_steps // max(max_frames, 2)))
    frames = []
    step_index = 0
    while True:
        for renderer, surface, session in zip(renderers, surfaces, sessions):
            renderer.draw(surface, spec, session.core, pulse=step_index,
                          radius=cfg.env.window_radius)
        _compose(canvas, surfaces, labels, theme, frame_width, frame_height)
        if step_index % stride == 0:
            frames.append(MazeRenderer.to_array(canvas))
        active = False
        for session in sessions:
            if not session.core.done:
                session.step()
                active = True
        if not active:
            break
        step_index += 1
    _compose(canvas, surfaces, labels, theme, frame_width, frame_height)
    frames.append(MazeRenderer.to_array(canvas))
    summaries = [
        {
            "success": session.core.success,
            "steps": session.core.steps,
            "optimal": session.optimal,
            "truncated": session.core.truncated,
        }
        for session in sessions
    ]
    return frames, summaries


def write_timeline(frames, gif_path: Path, png_path: Path) -> None:
    import imageio.v2 as imageio

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    write_animation(frames, gif_path)
    imageio.imwrite(png_path, frames[-1])
