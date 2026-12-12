"""Geração procedural de labirintos em grade ímpar. Não escolhe início/saída."""

import numpy as np

WALL = 1
FREE = 0


class MazeError(ValueError):
    """Parâmetro de labirinto inválido."""


def validate_params(size: int, algorithm: str, braid: float, open_walls: float) -> None:
    if not isinstance(size, int) or size < 3 or size % 2 == 0:
        raise MazeError(f"Tamanho inválido: {size!r}. Use inteiro ímpar >= 3.")
    if algorithm not in ("dfs", "prim"):
        raise MazeError(f"Algoritmo inválido: {algorithm!r}. Use 'dfs' ou 'prim'.")
    for name, value in (("braid", braid), ("open_walls", open_walls)):
        if not 0.0 <= float(value) <= 1.0:
            raise MazeError(f"{name} deve estar entre 0 e 1 (recebido {value!r}).")


def generate_maze(size: int, algorithm: str = "dfs", braid: float = 0.0,
                  open_walls: float = 0.0, seed: int = 0) -> np.ndarray:
    """Gera matriz (size, size): 1 = parede, 0 = livre, borda sempre parede."""
    validate_params(size, algorithm, braid, open_walls)
    rng = np.random.default_rng(seed)
    grid = np.ones((size, size), dtype=np.int8)
    if algorithm == "dfs":
        _carve_dfs(grid, rng)
    else:
        _carve_prim(grid, rng)
    if braid > 0.0:
        _apply_braid(grid, braid, rng)
    if open_walls > 0.0:
        _apply_open_walls(grid, open_walls, rng)
    return grid


def _carve_dfs(grid: np.ndarray, rng: np.random.Generator) -> None:
    size = grid.shape[0]
    cells = (size - 1) // 2
    stack = [(0, 0)]
    visited = {(0, 0)}
    grid[1, 1] = FREE
    while stack:
        cx, cy = stack[-1]
        options = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < cells and 0 <= ny < cells and (nx, ny) not in visited:
                options.append((nx, ny, dx, dy))
        if not options:
            stack.pop()
            continue
        nx, ny, dx, dy = options[int(rng.integers(len(options)))]
        grid[2 * cy + 1 + dy, 2 * cx + 1 + dx] = FREE
        grid[2 * ny + 1, 2 * nx + 1] = FREE
        visited.add((nx, ny))
        stack.append((nx, ny))


def _carve_prim(grid: np.ndarray, rng: np.random.Generator) -> None:
    size = grid.shape[0]
    cells = (size - 1) // 2
    start = (int(rng.integers(cells)), int(rng.integers(cells)))
    in_maze = {start}
    grid[2 * start[1] + 1, 2 * start[0] + 1] = FREE
    frontier: list[tuple[int, int, int, int]] = []

    def add(cx: int, cy: int) -> None:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < cells and 0 <= ny < cells and (nx, ny) not in in_maze:
                frontier.append((nx, ny, cx, cy))

    add(*start)
    while frontier:
        index = int(rng.integers(len(frontier)))
        cx, cy, px, py = frontier.pop(index)
        if (cx, cy) in in_maze:
            continue
        grid[2 * cy + 1, 2 * cx + 1] = FREE
        grid[cy + py + 1, cx + px + 1] = FREE
        in_maze.add((cx, cy))
        add(cx, cy)


def free_neighbors(grid: np.ndarray, r: int, c: int) -> int:
    """Quantos vizinhos ortogonais da célula (r, c) são livres."""
    size = grid.shape[0]
    count = 0
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < size and 0 <= cc < size and grid[rr, cc] == FREE:
            count += 1
    return count


def _dead_ends(grid: np.ndarray) -> list[tuple[int, int]]:
    size = grid.shape[0]
    out = []
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if grid[r, c] == FREE and free_neighbors(grid, r, c) <= 1:
                out.append((r, c))
    return out


def _apply_braid(grid: np.ndarray, frac: float, rng: np.random.Generator) -> None:
    size = grid.shape[0]
    for r, c in _dead_ends(grid):
        if rng.random() >= frac:
            continue
        candidates = []
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            rr, cc = r + dr, c + dc
            if grid[rr, cc] == WALL and 0 < rr < size - 1 and 0 < cc < size - 1:
                if free_neighbors(grid, rr, cc) >= 2:
                    candidates.append((rr, cc))
        if candidates:
            rr, cc = candidates[int(rng.integers(len(candidates)))]
            grid[rr, cc] = FREE


def _apply_open_walls(grid: np.ndarray, frac: float, rng: np.random.Generator) -> None:
    size = grid.shape[0]
    candidates = []
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if grid[r, c] == WALL and free_neighbors(grid, r, c) >= 1:
                candidates.append((r, c))
    if not candidates:
        return
    count = min(len(candidates), int(round(frac * len(candidates))))
    if count <= 0:
        return
    chosen = rng.choice(len(candidates), size=count, replace=False)
    for index in sorted(int(i) for i in chosen):
        r, c = candidates[index]
        grid[r, c] = FREE
