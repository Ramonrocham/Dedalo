"""Variação procedural determinística de cor e textura das células."""


def unit_noise(seed: int, x: int, y: int) -> float:
    """Ruído de valor determinístico em [0, 1)."""
    value = (int(seed) * 374761393 + int(x) * 668265263 + int(y) * 2246822519)
    value = (value ^ (value >> 13)) * 1274126177
    value = value ^ (value >> 16)
    return (value & 0xFFFFFFFF) / 0xFFFFFFFF


def shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(channel * factor))) for channel in color)


def mix(a: tuple[int, int, int], b: tuple[int, int, int],
        t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def wall_tint(wall: tuple[int, int, int], seed: int, x: int,
              y: int) -> tuple[int, int, int]:
    factor = 0.82 + 0.30 * unit_noise(seed, x, y)
    return shade(wall, factor)


def floor_tint(floor: tuple[int, int, int], wall: tuple[int, int, int],
               seed: int, x: int, y: int) -> tuple[int, int, int]:
    return mix(floor, wall, 0.04 + 0.06 * unit_noise(seed, x, y))
