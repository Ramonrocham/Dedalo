"""Faixas de seed disjuntas para treino, validação e benchmark."""

import numpy as np

TRAIN_BASE = 0
TRAIN_LIMIT = 10_000_000
VAL_BASE = 10_000_000
VAL_LIMIT = 20_000_000
BENCH_BASE = 20_000_000

SEED_RANGES = {
    "train": (TRAIN_BASE, TRAIN_LIMIT),
    "val": (VAL_BASE, VAL_LIMIT),
    "bench": (BENCH_BASE, 2**31 - 1),
}

PRESET_INDEX = {"easy": 0, "medium": 1, "hard": 2}


def train_seed(rng: np.random.Generator) -> int:
    """Sorteia uma seed de treino dentro da faixa permitida."""
    return int(rng.integers(TRAIN_BASE, TRAIN_LIMIT))


def suite_seed(size: int, preset: str, index: int, seed_range: str) -> int:
    """Seed determinística de suite: função de (tamanho, preset, índice)."""
    if seed_range not in SEED_RANGES:
        raise ValueError(f"Faixa de seed desconhecida: {seed_range!r}.")
    if preset not in PRESET_INDEX:
        raise ValueError(f"Preset desconhecido: {preset!r}.")
    base = SEED_RANGES[seed_range][0]
    return base + size * 100_000 + PRESET_INDEX[preset] * 10_000 + index


def in_range(seed: int, seed_range: str) -> bool:
    low, high = SEED_RANGES[seed_range]
    return low <= seed < high


def ranges_disjoint() -> bool:
    """True se train, val e bench não se cruzam."""
    return TRAIN_LIMIT <= VAL_BASE and VAL_LIMIT <= BENCH_BASE
