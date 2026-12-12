"""Classificação de falhas: loop, armadilha de beco ou vagueio."""

from dedalo.env.batch_runner import EpisodeRecord


def classify_failure(record: EpisodeRecord) -> str | None:
    """None para sucesso; senão 'loop', 'dead_end_trap' ou 'wandering'."""
    if record.success:
        return None
    # Detecta laço a partir do próprio EpisodeRecord (mesmo limiar de métricas).
    from dedalo.evaluation.episode_metrics import LOOP_THRESHOLD
    from collections import Counter

    counts = Counter(record.path)
    looped = bool(counts) and max(counts.values()) >= LOOP_THRESHOLD
    if looped:
        return "loop"
    if record.truncated and record.dead_end_entries > 0:
        return "dead_end_trap"
    return "wandering"


def failure_distribution(records: list[EpisodeRecord]) -> dict:
    failures = [r for r in records if not r.success]
    if not failures:
        return {"loop": 0.0, "dead_end_trap": 0.0, "wandering": 0.0}
    counts = {"loop": 0, "dead_end_trap": 0, "wandering": 0}
    for record in failures:
        counts[classify_failure(record)] += 1
    total = len(failures)
    return {key: value / total for key, value in counts.items()}


def failure_by_size(records: list[EpisodeRecord]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    sizes = sorted({r.size for r in records})
    for size in sizes:
        group = [r for r in records if r.size == size]
        out[str(size)] = failure_distribution(group)
    return out
