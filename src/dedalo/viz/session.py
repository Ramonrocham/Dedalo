"""Sessão de reprodução de um episódio, compartilhada por player e recorder."""

from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.observation import build_observation
from dedalo.maze.metrics import structural_metrics
from dedalo.maze.solver import bfs_distances


class EpisodeSession:
    def __init__(self, spec, cfg, policy):
        self.spec = spec
        self.cfg = cfg
        self.policy = policy
        dist_start = bfs_distances(spec.grid, spec.start)
        self.optimal = int(dist_start[spec.goal])
        self.structural = structural_metrics(spec.grid, spec.start, spec.goal)
        self.core = MazeEnvCore(
            spec.grid, spec.start, spec.goal,
            max_steps_for(self.optimal, cfg.env.steps_factor,
                          cfg.env.min_steps))

    def step(self) -> bool:
        if self.core.done:
            return False
        obs = build_observation(
            self.core, self.cfg.env.window_radius,
            int(getattr(self.policy, "obs_version", 1)),
            int(getattr(self.policy, "memory_radius", 10)))
        action = int(self.policy.act(obs, deterministic=True))
        self.core.step(action)
        return not self.core.done

    def restart(self) -> None:
        self.core.reset()
