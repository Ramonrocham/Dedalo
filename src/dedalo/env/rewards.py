"""Recompensa e shaping por potencial BFS (informação privilegiada só no treino)."""

import numpy as np

from dedalo.config.schema import EnvConfig


class RewardCalculator:
    def __init__(self, cfg: EnvConfig, dist_to_goal: np.ndarray,
                 gamma: float = 0.99):
        self.cfg = cfg
        self.dist = dist_to_goal
        self.gamma = float(gamma)

    def _potential(self, pos: tuple[int, int]) -> float:
        d = int(self.dist[pos])
        return -self.cfg.shaping.scale * max(d, 0)

    def compute(self, events: dict, pos_before: tuple[int, int],
                pos_after: tuple[int, int]) -> float:
        rewards = self.cfg.rewards
        value = float(rewards.step)
        if events["success"]:
            value += float(rewards.goal)
        if events["wall"]:
            value += float(rewards.wall)
        if events["revisit"]:
            value += float(rewards.revisit)
        elif not events["wall"] and not events["success"]:
            value += float(rewards.novelty)
        if self.cfg.shaping.mode == "bfs_potential" and not events["success"]:
            before = self._potential(pos_before)
            after = self._potential(pos_after)
            value += self.gamma * after - before
        return value
