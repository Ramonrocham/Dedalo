"""Métricas por episódio, a partir de um EpisodeRecord."""

from collections import Counter

from dedalo.env.batch_runner import EpisodeRecord

LOOP_THRESHOLD = 4  # célula visitada >= K vezes conta como laço
WALL_STUCK_THRESHOLD = 0.7


def cycle_period(path: list, max_period: int = 24) -> int | None:
    """Menor período p com o trecho final repetindo o anterior."""
    limit = min(max_period, len(path) // 2)
    for period in range(1, limit + 1):
        if path[-period:] == path[-2 * period:-period]:
            return period
    return None


def episode_metrics(record: EpisodeRecord) -> dict:
    steps = max(record.steps, 1)
    optimal = max(record.optimal_length, 1)
    path_ratio = (record.steps / optimal) if record.success else None
    spl = (optimal / max(record.steps, optimal)) if record.success else 0.0
    counts = Counter(record.path)
    loop_detected = bool(counts) and max(counts.values()) >= LOOP_THRESHOLD
    row = {
        "size": record.size,
        "preset": record.preset,
        "seed": record.seed,
        "success": record.success,
        "steps": record.steps,
        "optimal_length": record.optimal_length,
        "path_ratio": path_ratio,
        "spl": spl,
        "timeout": record.truncated,
        "revisit_ratio": record.revisit_steps / steps,
        "revisit_steps": record.revisit_steps,
        "dead_end_entries": record.dead_end_entries,
        "wall_bumps": record.wall_bumps,
        "max_consecutive_bumps": record.max_consecutive_bumps,
        "coverage": record.coverage,
        "cycle_period": cycle_period(record.path),
        "loop_detected": loop_detected,
        "inference_ms_per_step": record.inference_ms / steps,
        "best_dist": record.best_dist,
    }
    row.update({k: v for k, v in record.structural.items() if k not in row})
    return row


def records_to_rows(records: list[EpisodeRecord]) -> list[dict]:
    return [episode_metrics(record) for record in records]
