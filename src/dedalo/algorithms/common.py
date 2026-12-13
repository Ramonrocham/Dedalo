"""Utilitários compartilhados: checkpoints e orçamento de tempo."""

import time

from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.tracker import Tracker


class Deadline:
    """Orçamento de treino; budget <= 0 significa sem limite."""

    def __init__(self, budget_s: float, clock=time.perf_counter):
        self.budget_s = float(max(budget_s, 0.0))
        self._clock = clock
        self._started = clock()

    def elapsed(self) -> float:
        return self._clock() - self._started

    def expired(self) -> bool:
        return self.budget_s > 0 and self.elapsed() >= self.budget_s

    def remaining(self) -> float | None:
        if self.budget_s <= 0:
            return None
        return max(self.budget_s - self.elapsed(), 0.0)


class PercentCheckpoints:
    """Salva ckpt_p000..ckpt_p100 distribuídos ao longo de uma unidade de treino."""

    def __init__(self, tracker: Tracker, total_units: float,
                 count: int | None = None):
        self.tracker = tracker
        self.total_units = float(max(total_units, 1))
        count = int(count if count is not None else tracker.cfg.tracking.checkpoints)
        count = max(1, min(count, 100))
        self.percentages = sorted({round(i * 100.0 / count) for i in range(count + 1)})
        self.index = 0

    def maybe_save(self, policy: PolicyNet, done_units: float) -> None:
        progress = 100.0 * done_units / self.total_units
        while self.index < len(self.percentages):
            pct = self.percentages[self.index]
            if progress + 1e-9 < pct:
                break
            self.tracker.save_checkpoint(policy, f"ckpt_p{pct:03d}",
                                         {"progress_pct": pct})
            self.index += 1


def resolve_init_checkpoint(run_path, model: str = "best") -> str | None:
    """Caminho de checkpoint inicial a partir de uma pasta de run."""
    for name in (f"{model}.pt", "best.pt", "final.pt"):
        candidate = run_path / "models" / name
        if candidate.is_file():
            return str(candidate)
    return None
