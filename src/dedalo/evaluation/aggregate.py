"""Agregação por tamanho x preset, com intervalo de confiança de Wilson 95%."""

import math

import numpy as np

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Intervalo de confiança de Wilson para uma proporção."""
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def aggregate_by_cell(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        key = (int(row["size"]), str(row["preset"]))
        groups.setdefault(key, []).append(row)
    cells = []
    for (size, preset), group in sorted(groups.items()):
        n = len(group)
        wins = sum(1 for r in group if r["success"])
        low, high = wilson_interval(wins, n)
        ratios = [r["path_ratio"] for r in group if r.get("path_ratio") is not None]
        cells.append({
            "size": size,
            "preset": preset,
            "n": n,
            "success": wins / n,
            "ci_low": low,
            "ci_high": high,
            "spl": _mean([r["spl"] for r in group]) or 0.0,
            "path_ratio": _mean(ratios),
            "path_ratio_median": float(np.median(ratios)) if ratios else None,
            "timeout_rate": sum(1 for r in group if r["timeout"]) / n,
            "revisit_ratio": _mean([r["revisit_ratio"] for r in group]) or 0.0,
        })
    return cells


def _success_rate(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return sum(1 for r in rows if r["success"]) / len(rows)


def max_size_with(rows: list[dict], preset: str, threshold: float) -> int | None:
    sizes = sorted({int(r["size"]) for r in rows if r["preset"] == preset})
    best = None
    for size in sizes:
        group = [r for r in rows if r["preset"] == preset and int(r["size"]) == size]
        rate = _success_rate(group)
        if rate is not None and rate >= threshold:
            best = size
    return best


def generalization(rows: list[dict], train_sizes: list[int]) -> dict:
    low, high = min(train_sizes), max(train_sizes)
    inside = [r for r in rows if low <= int(r["size"]) <= high]
    larger = [r for r in rows if int(r["size"]) > high]
    smaller = [r for r in rows if int(r["size"]) < low]
    success_train = _success_rate(inside)
    success_larger = _success_rate(larger)
    gap = (success_train - success_larger
           if success_train is not None and success_larger is not None else None)
    presets = sorted({str(r["preset"]) for r in rows})
    return {
        "success_train_range": success_train,
        "success_unseen_larger": success_larger,
        "success_unseen_smaller": _success_rate(smaller),
        "generalization_gap": gap,
        "max_size_90": {p: max_size_with(rows, p, 0.9) for p in presets},
        "max_size_50": {p: max_size_with(rows, p, 0.5) for p in presets},
    }


def aggregate(rows: list[dict], train_sizes: list[int]) -> dict:
    return {"cells": aggregate_by_cell(rows),
            "generalization": generalization(rows, train_sizes)}
