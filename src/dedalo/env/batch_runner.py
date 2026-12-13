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
    start_dist: int
    wall_bumps: int
    revisit_steps: int
    dead_end_entries: int
    best_dist: int
    inference_ms: float
    path: list = field(default_factory=list)
    structural: dict = field(default_factory=dict)
    max_consecutive_bumps: int = 0
    coverage: float = 0.0


@dataclass
class PreparedEpisode:
    spec: MazeSpec
    core: MazeEnvCore
    dist_goal: np.ndarray
    optimal: int
    start_dist: int


class BatchRunner:
    """Usado por avaliação, DAgger, evolução e gravação."""

    def __init__(self, policy: Any, window_radius: int, steps_factor: float = 10.0,
                 min_steps: int = 100, compute_structural: bool = True,
                 keep_path: bool = True, deterministic: bool = True):
        self.policy = policy
        self.radius = int(window_radius)
        self.steps_factor = float(steps_factor)
        self.min_steps = int(min_steps)
        self.compute_structural = bool(compute_structural)
        self.keep_path = bool(keep_path)
        self.obs_version = int(getattr(policy, "obs_version", 1))
        self.memory_radius = int(getattr(policy, "memory_radius", 10))
        self.deterministic = bool(deterministic)

    def prepare(self, spec: MazeSpec) -> PreparedEpisode:
        dist_start = bfs_distances(spec.grid, spec.start)
        optimal = int(dist_start[spec.goal])
        max_steps = max_steps_for(optimal, self.steps_factor, self.min_steps)
        dist_goal = bfs_distances(spec.grid, spec.goal)
        core = MazeEnvCore(spec.grid, spec.start, spec.goal, max_steps)
        return PreparedEpisode(spec=spec, core=core, dist_goal=dist_goal,
                               optimal=optimal,
                               start_dist=int(dist_goal[spec.start]))

    def run(self, specs: list[MazeSpec]) -> list[EpisodeRecord]:
        return self.run_prepared([self.prepare(spec) for spec in specs])

    def run_prepared(self, prepared: list[PreparedEpisode]) -> list[EpisodeRecord]:
        n = len(prepared)
        cores = [p.core for p in prepared]
        for core in cores:
            core.reset()
        best_dist = [p.start_dist for p in prepared]
        records: list[EpisodeRecord | None] = [None] * n
        inference_ms = [0.0] * n
        active = list(range(n))
        has_batch = hasattr(self.policy, "act_batch")
        while active:
            if has_batch:
                t0 = time.perf_counter()
                actions = self.policy.act_batch(
                    [cores[i] for i in active],
                    [prepared[i].dist_goal for i in active])
                elapsed = (time.perf_counter() - t0) * 1000.0
            else:
                observations = [
                    build_observation(cores[i], self.radius, self.obs_version,
                                      self.memory_radius)
                    for i in active
                ]
                batched = {
                    key: np.stack([obs[key] for obs in observations])
                    for key in observations[0]
                }
                t0 = time.perf_counter()
                actions = self.policy.act(batched,
                                          deterministic=self.deterministic)
                elapsed = (time.perf_counter() - t0) * 1000.0
            actions = np.asarray(actions).reshape(-1)
            share = elapsed / max(len(active), 1)
            for k, idx in enumerate(active):
                core = cores[idx]
                events = core.step(int(actions[k]))
                inference_ms[idx] += share
                d = int(prepared[idx].dist_goal[core.pos])
                if d >= 0:
                    best_dist[idx] = min(best_dist[idx], d)
                if core.done:
                    spec = prepared[idx].spec
                    structural = (structural_metrics(spec.grid, spec.start, spec.goal)
                                  if self.compute_structural else {})
                    records[idx] = EpisodeRecord(
                        size=spec.size, preset=spec.preset, seed=spec.seed,
                        algorithm=spec.algorithm, success=core.success,
                        steps=core.steps, truncated=core.truncated,
                        optimal_length=prepared[idx].optimal,
                        start_dist=prepared[idx].start_dist,
                        wall_bumps=core.wall_bumps,
                        revisit_steps=core.revisit_steps,
                        dead_end_entries=core.dead_end_entries,
                        best_dist=best_dist[idx],
                        inference_ms=inference_ms[idx],
                        path=list(core.path) if self.keep_path else [],
                        structural=structural,
                        max_consecutive_bumps=core.max_bump_streak,
                        coverage=self._coverage(core, spec),
                    )
            active = [i for i in active if not cores[i].done]
        return [r for r in records if r is not None]

    @staticmethod
    def _coverage(core: MazeEnvCore, spec: MazeSpec) -> float:
        free = int((spec.grid == 0).sum())
        return len(set(core.path)) / max(free, 1)
