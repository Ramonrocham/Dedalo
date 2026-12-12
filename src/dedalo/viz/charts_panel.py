"""Sparklines e contadores em pygame para a janela ao vivo."""

import pygame

from dedalo.viz.theme import get_theme

PANEL_METRICS = {
    "bc": ["loss", "action_acc", "val_success_overall"],
    "dagger": ["rollout_success", "loss", "action_acc", "beta", "buffer_size"],
    "ppo": ["train_success", "ep_rew_mean", "entropy", "approx_kl", "fps"],
    "evolution": ["fitness_best", "fitness_mean", "diversity", "sigma"],
}


def _recent(records: list[dict], key: str, limit: int = 80) -> list[float]:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values[-limit:]


def _draw_sparkline(surface, rect, values, color) -> None:
    if len(values) < 2:
        return
    low, high = min(values), max(values)
    span = high - low if high != low else 1.0
    points = []
    for index, value in enumerate(values):
        x = rect.left + int(index * rect.width / max(len(values) - 1, 1))
        y = rect.bottom - int((value - low) / span * rect.height)
        points.append((x, y))
    pygame.draw.lines(surface, color, False, points, 2)


def _last_fitness(records: list[dict]) -> list[float]:
    for record in reversed(records):
        values = record.get("fitness_values")
        if isinstance(values, list) and values:
            return [float(value) for value in values]
    return []


def _draw_strip(surface, rect, values, color) -> None:
    if not values:
        return
    low, high = min(values), max(values)
    span = high - low if high != low else 1.0
    for index, value in enumerate(values):
        x = rect.left + int(index * rect.width / max(len(values) - 1, 1))
        y = rect.bottom - int((value - low) / span * rect.height)
        pygame.draw.circle(surface, color, (x, y), 2)


def draw_panel(surface, rect, records: list[dict], algo: str,
               title: str = "", theme_name: str = "neon") -> None:
    theme = get_theme(theme_name)
    pygame.draw.rect(surface, theme.panel, rect)
    pygame.draw.rect(surface, theme.grid_line, rect, 1)
    font = pygame.font.SysFont("consolas", 15)
    small = pygame.font.SysFont("consolas", 12)
    if title:
        surface.blit(font.render(title, True, theme.accent),
                     (rect.left + 12, rect.top + 8))
    keys = PANEL_METRICS.get(algo, [])
    strip_height = 58 if algo == "evolution" else 0
    row_height = max(42, (rect.height - 38 - strip_height) // max(len(keys), 1))
    for index, key in enumerate(keys):
        values = _recent(records, key)
        top = rect.top + 34 + index * row_height
        label = f"{key}: {values[-1]:.4g}" if values else f"{key}: —"
        surface.blit(small.render(label, True, theme.text),
                     (rect.left + 12, top))
        spark_rect = pygame.Rect(rect.left + 12, top + 17,
                                 rect.width - 24, max(10, row_height - 25))
        _draw_sparkline(surface, spark_rect, values, theme.accent)
    if strip_height:
        top = rect.bottom - strip_height
        surface.blit(small.render("distribuição de fitness", True, theme.muted),
                     (rect.left + 12, top + 2))
        strip_rect = pygame.Rect(rect.left + 12, top + 18, rect.width - 24,
                                 strip_height - 26)
        _draw_strip(surface, strip_rect, _last_fitness(records), theme.goal)
