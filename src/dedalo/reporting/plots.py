"""Gráficos matplotlib (tema escuro) para runs e comparações."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLOT_STYLE = {
    "figure.facecolor": "#0b0f18",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#dbeafe",
    "text.color": "#e5e7eb",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#263244",
    "axes.grid": True,
    "savefig.facecolor": "#0b0f18",
}
COLORS = ["#38bdf8", "#f472b6", "#facc15", "#34d399", "#a78bfa"]


def _style():
    plt.rcParams.update(PLOT_STYLE)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _val_curve(records: list[dict]) -> tuple[list[int], list[float]]:
    steps, values = [], []
    for record in records:
        if record.get("kind") == "val" and "val_success_overall" in record:
            steps.append(int(record.get("step", 0)))
            values.append(float(record["val_success_overall"]))
    return steps, values


def plot_learning_curve(records: list[dict], path: Path, title: str = "") -> Path | None:
    steps, values = _val_curve(records)
    if not values:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(steps, values, color=COLORS[0], linewidth=2)
    ax.set_xlabel("passos / iteração / geração")
    ax.set_ylabel("sucesso na validação")
    ax.set_ylim(0, 1.02)
    ax.set_title(title or "Curva de validação")
    return _save(fig, path)


def _by_size(cells: list[dict]) -> dict[int, tuple[float, float]]:
    grouped: dict[int, list[dict]] = {}
    for cell in cells:
        grouped.setdefault(int(cell["size"]), []).append(cell)
    out = {}
    for size, group in grouped.items():
        mean = float(np.mean([cell["success"] for cell in group]))
        low = float(np.mean([cell["ci_low"] for cell in group]))
        high = float(np.mean([cell["ci_high"] for cell in group]))
        out[size] = (mean, max(mean - low, high - mean))
    return out


def plot_success_by_size(cells: list[dict], path: Path, title: str = "") -> Path | None:
    values = _by_size(cells)
    if not values:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sizes = sorted(values)
    means = [values[size][0] for size in sizes]
    errors = [values[size][1] for size in sizes]
    ax.errorbar(sizes, means, yerr=errors, marker="o", color=COLORS[0],
                capsize=4, linewidth=2)
    ax.set_xlabel("tamanho do labirinto")
    ax.set_ylabel("sucesso")
    ax.set_ylim(0, 1.05)
    ax.set_title(title or "Sucesso por tamanho (IC95%)")
    return _save(fig, path)


def plot_heatmap(cells: list[dict], path: Path, title: str = "") -> Path | None:
    if not cells:
        return None
    sizes = sorted({int(cell["size"]) for cell in cells})
    presets = sorted({str(cell["preset"]) for cell in cells})
    matrix = np.full((len(presets), len(sizes)), np.nan)
    for cell in cells:
        row = presets.index(str(cell["preset"]))
        col = sizes.index(int(cell["size"]))
        matrix[row, col] = float(cell["success"])
    _style()
    fig, ax = plt.subplots(figsize=(max(6, len(sizes) * 0.8), 3.6))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(sizes)), [str(size) for size in sizes])
    ax.set_yticks(range(len(presets)), presets)
    ax.set_xlabel("tamanho")
    ax.set_title(title or "Sucesso por tamanho x preset")
    for row in range(len(presets)):
        for col in range(len(sizes)):
            if not np.isnan(matrix[row, col]):
                ax.text(col, row, f"{matrix[row, col] * 100:.0f}%",
                        ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.025)
    return _save(fig, path)


def plot_failures(failures: dict, path: Path, title: str = "") -> Path | None:
    if not failures:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    labels = list(failures)
    values = [failures[key] for key in labels]
    ax.bar(labels, values, color=[COLORS[i % len(COLORS)] for i in range(len(labels))])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("fração das falhas")
    ax.set_title(title or "Como o agente falha")
    return _save(fig, path)


def plot_comparison_success(runs: list[dict], path: Path) -> Path | None:
    if not runs:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for index, run in enumerate(runs):
        values = _by_size(run.get("benchmark", {}).get("cells", []))
        if not values:
            continue
        sizes = sorted(values)
        ax.errorbar(sizes, [values[s][0] for s in sizes],
                    yerr=[values[s][1] for s in sizes], marker="o", capsize=3,
                    label=run.get("algo", "?"), color=COLORS[index % len(COLORS)])
    ax.set_xlabel("tamanho do labirinto")
    ax.set_ylabel("sucesso")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Sucesso por tamanho — comparação")
    return _save(fig, path)


def plot_comparison_heatmaps(runs: list[dict], path: Path) -> Path | None:
    if not runs:
        return None
    _style()
    fig, axes = plt.subplots(1, len(runs), figsize=(4.3 * len(runs), 3.8),
                             squeeze=False)
    for ax, run in zip(axes[0], runs):
        cells = run.get("benchmark", {}).get("cells", [])
        sizes = sorted({int(cell["size"]) for cell in cells})
        presets = sorted({str(cell["preset"]) for cell in cells})
        matrix = np.full((len(presets), len(sizes)), np.nan)
        for cell in cells:
            matrix[presets.index(cell["preset"]), sizes.index(int(cell["size"]))] = cell["success"]
        ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
        ax.set_yticks(range(len(presets)), presets)
        ax.set_title(run.get("algo", "?"))
    return _save(fig, path)


def plot_learning_comparison(runs: list[dict], path: Path, x_key: str = "step") -> Path | None:
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    plotted = False
    for index, run in enumerate(runs):
        curve = run.get("learning_curve", [])
        if not curve:
            continue
        ax.plot([point.get(x_key, 0) for point in curve],
                [point.get("val_success", 0) for point in curve],
                label=run.get("algo", "?"), color=COLORS[index % len(COLORS)])
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("tempo (s)" if x_key == "t" else "passos")
    ax.set_ylabel("sucesso na validação")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Curvas de aprendizado")
    return _save(fig, path)


def plot_cost_vs_success(runs: list[dict], path: Path) -> Path | None:
    if not runs:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for index, run in enumerate(runs):
        cost = run.get("cost", {}).get("duration_s") or 0
        success = run.get("generalization", {}).get("success_train_range") or 0
        ax.scatter(cost, success, s=80, color=COLORS[index % len(COLORS)])
        ax.annotate(run.get("algo", "?"), (cost, success),
                    textcoords="offset points", xytext=(6, 5))
    ax.set_xlabel("duração do treino (s)")
    ax.set_ylabel("sucesso na faixa de treino")
    ax.set_ylim(0, 1.05)
    ax.set_title("Custo x resultado")
    return _save(fig, path)


def plot_path_ratio(runs: list[dict], path: Path) -> Path | None:
    if not runs:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels, values = [], []
    for run in runs:
        cells = run.get("benchmark", {}).get("cells", [])
        ratios = [c["path_ratio"] for c in cells if c.get("path_ratio") is not None]
        labels.append(run.get("algo", "?"))
        values.append(float(np.mean(ratios)) if ratios else 0.0)
    ax.bar(labels, values, color=[COLORS[i % len(COLORS)] for i in range(len(labels))])
    ax.set_ylabel("passos / ótimo")
    ax.set_title("Eficiência dos caminhos bem-sucedidos")
    return _save(fig, path)
