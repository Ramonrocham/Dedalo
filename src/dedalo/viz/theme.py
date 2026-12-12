"""Paletas visuais do projeto. Nenhum asset externo."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    name: str
    bg: tuple[int, int, int]
    wall: tuple[int, int, int]
    floor: tuple[int, int, int]
    goal: tuple[int, int, int]
    agent: tuple[int, int, int]
    trail_start: tuple[int, int, int]
    trail_end: tuple[int, int, int]
    text: tuple[int, int, int]
    muted: tuple[int, int, int]
    panel: tuple[int, int, int]
    accent: tuple[int, int, int]
    grid_line: tuple[int, int, int]


THEMES = {
    "neon": Theme(
        "neon", bg=(9, 11, 20), wall=(30, 42, 64),
        floor=(14, 19, 31), goal=(255, 214, 102),
        agent=(238, 246, 255), trail_start=(30, 220, 220),
        trail_end=(230, 70, 220), text=(225, 235, 250),
        muted=(120, 138, 165), panel=(17, 23, 38),
        accent=(88, 220, 255), grid_line=(24, 32, 50),
    ),
    "paper": Theme(
        "paper", bg=(242, 236, 222), wall=(86, 72, 58),
        floor=(231, 222, 203), goal=(176, 75, 45),
        agent=(34, 34, 34), trail_start=(196, 104, 64),
        trail_end=(70, 92, 140), text=(48, 42, 36),
        muted=(120, 108, 92), panel=(249, 244, 232),
        accent=(176, 75, 45), grid_line=(214, 204, 185),
    ),
    "terminal": Theme(
        "terminal", bg=(0, 8, 0), wall=(18, 48, 18),
        floor=(2, 16, 2), goal=(180, 255, 120),
        agent=(220, 255, 220), trail_start=(30, 160, 50),
        trail_end=(120, 255, 120), text=(180, 255, 180),
        muted=(70, 130, 70), panel=(2, 18, 2),
        accent=(80, 255, 110), grid_line=(12, 34, 12),
    ),
}


def get_theme(name: str) -> Theme:
    if name not in THEMES:
        raise ValueError(f"Tema desconhecido: {name!r}. Use {', '.join(THEMES)}.")
    return THEMES[name]


def next_theme(name: str) -> str:
    names = list(THEMES)
    return names[(names.index(name) + 1) % len(names)]
