"""Classificação de falhas mutuamente exclusivas."""

from collections import Counter

from dedalo.env.batch_runner import EpisodeRecord
from dedalo.evaluation.episode_metrics import (
    LOOP_THRESHOLD,
    WALL_STUCK_THRESHOLD,
)

FAILURE_KINDS = ("wall_stuck", "loop", "dead_end_trap", "wandering")


def classify_failure(record: EpisodeRecord) -> str | None:
    """None para sucesso; senão uma das FAILURE_KINDS."""
    if record.success:
        return None
    steps = max(record.steps, 1)
    if record.wall_bumps / steps > WALL_STUCK_THRESHOLD:
        return "wall_stuck"
    counts = Counter(record.path)
    if counts and max(counts.values()) >= LOOP_THRESHOLD:
        return "loop"
    if record.truncated and record.dead_end_entries > 0:
        return "dead_end_trap"
    return "wandering"


def failure_distribution(records: list[EpisodeRecord]) -> dict:
    failures = [r for r in records if not r.success]
    if not failures:
        return {kind: 0.0 for kind in FAILURE_KINDS}
    counts = {kind: 0 for kind in FAILURE_KINDS}
    for record in failures:
        counts[classify_failure(record)] += 1
    total = len(failures)
    return {key: value / total for key, value in counts.items()}


def failure_by_size(records: list[EpisodeRecord]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for size in sorted({r.size for r in records}):
        group = [r for r in records if r.size == size]
        out[str(size)] = failure_distribution(group)
    return out
