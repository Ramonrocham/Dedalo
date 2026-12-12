"""Interface comum dos algoritmos e tratamento de Ctrl+C."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from dedalo.config.schema import Config
from dedalo.models.checkpoint import load_checkpoint
from dedalo.models.factory import build_policy
from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.tracker import Tracker


class Algorithm(ABC):
    name: str = ""

    def __init__(self, cfg: Config, tracker: Tracker, rng: np.random.Generator,
                 init_from: str | Path | None = None):
        self.cfg = cfg
        self.tracker = tracker
        self.rng = rng
        self.init_from = init_from
        self.policy = build_policy(cfg)
        if init_from is not None:
            self._load_init(init_from)
        self.tracker.set_manifest(n_params=self.policy.n_params(),
                                  model_preset=cfg.model.preset)

    def _load_init(self, path: str | Path) -> None:
        loaded, _ = load_checkpoint(path)
        try:
            self.policy.load_state_dict(loaded.state_dict())
        except RuntimeError as exc:
            raise RuntimeError(
                f"Checkpoint {path} incompatível com a arquitetura atual "
                f"({self.cfg.model.preset}): {exc}"
            ) from exc
        self.tracker.echo(f"Pesos inicializados de {path}")

    def current_policy(self) -> PolicyNet:
        return self.policy

    def train(self) -> None:
        try:
            self._train()
        except KeyboardInterrupt:
            self.tracker.save_checkpoint(self.policy, "final")
            self.tracker.finish("interrupted")
            raise

    @abstractmethod
    def _train(self) -> None:
        ...
