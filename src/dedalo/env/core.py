"""Dinâmica do labirinto em numpy, sem gym: posição, passo, colisão, visitas."""

import numpy as np

from dedalo.maze.solver import ACTIONS, in_bounds


def max_steps_for(optimal_length: int, steps_factor: float, min_steps: int) -> int:
    """max(min_steps, steps_factor * comprimento ótimo)."""
    return max(int(min_steps), int(round(steps_factor * max(optimal_length, 1))))


class MazeEnvCore:
    """Um labirinto, um agente. Base do gym wrapper, batch runner e avaliador."""

    def __init__(self, grid: np.ndarray, start: tuple[int, int],
                 goal: tuple[int, int], max_steps: int):
        self.grid = grid
        self.start = start
        self.goal = goal
        self.max_steps = int(max_steps)
        self._dead_end_mask = self._compute_dead_ends()
        self.reset()

    def _compute_dead_ends(self) -> np.ndarray:
        free = (self.grid == 0).astype(np.int8)
        neighbours = np.zeros_like(free, dtype=np.int8)
        neighbours[1:, :] += free[:-1, :]
        neighbours[:-1, :] += free[1:, :]
        neighbours[:, 1:] += free[:, :-1]
        neighbours[:, :-1] += free[:, 1:]
        return (free == 1) & (neighbours <= 1)

    def reset(self) -> None:
        self.pos = self.start
        self.steps = 0
        self.visits = np.zeros(self.grid.shape, dtype=np.int32)
        self.visits[self.pos] += 1
        self.seen = np.zeros(self.grid.shape, dtype=bool)
        self.seen_wall = np.zeros(self.grid.shape, dtype=bool)
        self.last_action = -1
        self.wall_bumps = 0
        self.bump_streak = 0
        self.max_bump_streak = 0
        self.revisit_steps = 0
        self.dead_end_entries = 0
        self.success = False
        self.truncated = False
        self.done = False
        self.path = [self.pos]

    def remember(self, radius: int) -> None:
        """Marca como conhecidas as células da janela atual (sem olhar o futuro)."""
        r0, c0 = self.pos
        size = self.grid.shape[0]
        for i in range(2 * radius + 1):
            for j in range(2 * radius + 1):
                r, c = r0 - radius + i, c0 - radius + j
                if 0 <= r < size and 0 <= c < size:
                    self.seen[r, c] = True
                    if self.grid[r, c] != 0:
                        self.seen_wall[r, c] = True

    def valid_actions(self) -> np.ndarray:
        """Máscara booleana das ações cujo destino não é parede."""
        r, c = self.pos
        mask = np.zeros(4, dtype=bool)
        for action, (dr, dc) in enumerate(ACTIONS):
            nr, nc = r + dr, c + dc
            mask[action] = (in_bounds(self.grid, nr, nc)
                            and self.grid[nr, nc] == 0)
        return mask

    def step(self, action: int) -> dict:
        if self.done:
            raise RuntimeError("step() chamado após o fim do episódio; use reset().")
        action = int(action)
        dr, dc = ACTIONS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        self.steps += 1
        self.last_action = action
        wall = not in_bounds(self.grid, nr, nc) or self.grid[nr, nc] != 0
        if wall:
            self.wall_bumps += 1
            self.bump_streak += 1
            self.max_bump_streak = max(self.max_bump_streak, self.bump_streak)
        else:
            self.bump_streak = 0
            revisit = self.visits[nr, nc] > 0
            if revisit:
                self.revisit_steps += 1
            self.pos = (nr, nc)
            self.visits[nr, nc] += 1
            self.path.append(self.pos)
            if self._dead_end_mask[nr, nc] and self.pos != self.goal:
                self.dead_end_entries += 1
        self.success = self.pos == self.goal
        self.truncated = (not self.success) and self.steps >= self.max_steps
        self.done = self.success or self.truncated
        return {
            "wall": wall,
            "revisit": (not wall) and self.visits[self.pos] > 1,
            "success": self.success,
            "truncated": self.truncated,
            "done": self.done,
            "pos": self.pos,
        }
