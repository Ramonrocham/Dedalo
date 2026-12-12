"""N episódios em lockstep com um único forward batelado por passo."""

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.observation import build_observation
from dedalo.maze.metrics import structural_metrics
from dedalo.maze.spec import MazeSpec
from dedalo.maze.solver import bfs_distances


@dataclass
class EpisodeRecord:
    size: int
    preset: str | None
    seed: int
    algorithm: str
    success: bool
    steps: int
    truncated: bool
    optimal_length: int
    wall_bumps: int
    revisit_steps: int
    dead_end_entries: int
    best_dist: int
    inference_ms: float
    path: list = field(default_factory=list)
    structural: dict = field(default_factory=dict)


class BatchRunner:
    """Usado por avaliação, DAgger, evolução e gravação."""

    def __init__(self, policy: Any, window_radius: int, steps_factor: float = 10.0,
                 min_steps: int = 100):
        self.policy = policy
        self.radius = int(window_radius)
        self.steps_factor = float(steps_factor)
        self.min_steps = int(min_steps)

    def _make_core(self, spec: MazeSpec) -> MazeEnvCore:
        dist_start = bfs_distances(spec.grid, spec.start)
        optimal = int(dist_start[spec.goal])
        max_steps = max_steps_for(optimal, self.steps_factor, self.min_steps)
        return MazeEnvCore(spec.grid, spec.start, spec.goal, max_steps)

    def run(self, specs: list[MazeSpec]) -> list[EpisodeRecord]:
        n = len(specs)
        cores = [self._make_core(spec) for spec in specs]
        dist_goal = [bfs_distances(spec.grid, spec.goal) for spec in specs]
        optimal = [int(bfs_distances(spec.grid, spec.start)[spec.goal])
                   for spec in specs]
        best_dist = [int(dist_goal[i][cores[i].start]) for i in range(n)]
        records: list[EpisodeRecord | None] = [None] * n
        inference_ms = [0.0] * n
        active = list(range(n))
        has_batch = hasattr(self.policy, "act_batch")
        while active:
            if has_batch:
                t0 = time.perf_counter()
                actions = self.policy.act_batch([cores[i] for i in active],
                                                [dist_goal[i] for i in active])
                elapsed = (time.perf_counter() - t0) * 1000.0
            else:
                observations = [build_observation(cores[i], self.radius) for i in active]
                batched = {
                    "window": np.stack([obs["window"] for obs in observations]),
                    "vec": np.stack([obs["vec"] for obs in observations]),
                }
                t0 = time.perf_counter()
                actions = self.policy.act(batched, deterministic=True)
                elapsed = (time.perf_counter() - t0) * 1000.0
            actions = np.asarray(actions).reshape(-1)
            share = elapsed / max(len(active), 1)
            for k, idx in enumerate(active):
                core = cores[idx]
                events = core.step(int(actions[k]))
                inference_ms[idx] += share
                d = int(dist_goal[idx][core.pos])
                if d >= 0:
                    best_dist[idx] = min(best_dist[idx], d)
                if core.done:
                    spec = specs[idx]
                    records[idx] = EpisodeRecord(
                        size=spec.size, preset=spec.preset, seed=spec.seed,
                        algorithm=spec.algorithm, success=core.success,
                        steps=core.steps, truncated=core.truncated,
                        optimal_length=optimal[idx], wall_bumps=core.wall_bumps,
                        revisit_steps=core.revisit_steps,
                        dead_end_entries=core.dead_end_entries,
                        best_dist=best_dist[idx],
                        inference_ms=inference_ms[idx],
                        path=list(core.path),
                        structural=structural_metrics(spec.grid, spec.start, spec.goal),
                    )
            active = [i for i in active if not cores[i].done]
        return [r for r in records if r is not None]
