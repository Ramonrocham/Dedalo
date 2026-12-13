"""Comparação de runs avaliadas no mesmo benchmark."""

import json
from pathlib import Path

from dedalo.reporting import plots
from dedalo.reporting.summary import build_summary
from dedalo.tracking.run_dir import resolve_run


def load_summaries(runs: list[str], root: Path) -> list[dict]:
    return [build_summary(resolve_run(root, run)) for run in runs]


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _check_versions(summaries: list[dict]) -> int:
    versions = {summary["benchmark"].get("benchmark_version") for summary in summaries}
    if None in versions:
        raise ValueError("Há run sem benchmark avaliado; rode `eval` antes de comparar.")
    if len(versions) > 1:
        raise ValueError(f"Runs comparadas em versões diferentes: {sorted(versions)}.")
    return int(next(iter(versions)))


def compare_payload(summaries: list[dict]) -> dict:
    version = _check_versions(summaries)
    runs = []
    for summary in summaries:
        runs.append({
            "run_id": summary["run_id"],
            "algo": summary["algo"],
            "tag": summary["tag"],
            "cost": summary["cost"],
            "setup": summary["setup"],
            "benchmark": summary["benchmark"],
            "generalization": summary["generalization"],
            "failures": summary["failures"],
            "learning_curve": summary["learning_curve"],
            "identity": summary.get("identity", {}),
        })
    return {"benchmark_version": version,
            "suite": summaries[0]["benchmark"].get("suite"), "runs": runs}


def comparison_markdown(payload: dict) -> str:
    lines = [f"# Comparação — benchmark v{payload['benchmark_version']}", ""]
    lines.append("| run | algoritmo | duração (s) | passos | sucesso treino | "
                 "sucesso maior | gap |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for run in payload["runs"]:
        gen = run["generalization"]
        lines.append(
            f"| {run['run_id']} | {run['algo']} | {run['cost']['duration_s']} | "
            f"{run['cost']['env_steps']} | {_pct(gen.get('success_train_range'))} | "
            f"{_pct(gen.get('success_unseen_larger'))} | "
            f"{_pct(gen.get('generalization_gap'))} |")
    lines += ["", "## Generalização por preset", ""]
    lines.append("| run | preset | max_size_90 | max_size_50 |")
    lines.append("|---|---|---:|---:|")
    for run in payload["runs"]:
        gen = run["generalization"]
        presets = sorted(set(gen.get("max_size_90", {})) |
                         set(gen.get("max_size_50", {})))
        for preset in presets:
            lines.append(f"| {run['run_id']} | {preset} | "
                         f"{gen.get('max_size_90', {}).get(preset, '—')} | "
                         f"{gen.get('max_size_50', {}).get(preset, '—')} |")
    mode_rows = [(run, mode, data) for run in payload["runs"]
                 for mode, data in run["benchmark"].get("modes", {}).items()]
    if mode_rows:
        lines += ["", "## Sucesso por modo", "",
                  "| run | modo | episódios | sucesso |", "|---|---|---:|---:|"]
        for run, mode, data in mode_rows:
            lines.append(f"| {run['run_id']} | {mode} | "
                         f"{data.get('n_episodes', 0)} | "
                         f"{_pct(data.get('success_overall'))} |")
    lines += ["", "## Falhas", ""]
    for run in payload["runs"]:
        failures = run.get("failures") or {}
        text = ", ".join(f"{key}: {value:.1%}" for key, value in failures.items())
        lines.append(f"- **{run['algo']}**: {text or '_sem dados_'}")
    lines += ["", "## Arquivos", "",
              "Os números exatos e os intervalos de confiança estão em "
              "`comparison.json` e nos `summary_posts.json` de cada run."]
    return "\n".join(lines) + "\n"


def write_comparison(payload: dict, out_dir: Path, root: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "comparison.md").write_text(comparison_markdown(payload),
                                            encoding="utf-8")
    runs = payload["runs"]
    plot_dir = out_dir / "plots"
    plots.plot_comparison_success(runs, plot_dir / "success_by_size.png")
    plots.plot_comparison_heatmaps(runs, plot_dir / "heatmaps.png")
    plots.plot_learning_comparison(runs, plot_dir / "learning_steps.png", "step")
    plots.plot_learning_comparison(runs, plot_dir / "learning_time.png", "t")
    plots.plot_cost_vs_success(runs, plot_dir / "cost_vs_success.png")
    plots.plot_path_ratio(runs, plot_dir / "path_ratio.png")
    for run in runs:
        plots.plot_failures(run.get("failures", {}),
                            plot_dir / f"failures_{run['algo']}.png",
                            run["algo"])
    if root is not None:
        write_side_by_side(runs, root, out_dir / "side_by_side.gif")


def write_side_by_side(runs: list[dict], root: Path, gif_path: Path) -> Path | None:
    """GIF com as políticas das runs resolvendo o mesmo labirinto, lado a lado."""
    try:
        from dedalo.config.loader import load_saved_config
        from dedalo.evaluation.evaluator import best_checkpoint
        from dedalo.maze.presets import make_preset_maze
        from dedalo.models.checkpoint import load_checkpoint
        from dedalo.viz.timeline import render_timeline, write_timeline
    except ImportError:
        return None
    run_paths = [Path(root) / run["run_id"] for run in runs]
    try:
        policies = [load_checkpoint(best_checkpoint(path))[0] for path in run_paths]
        cfg = load_saved_config(run_paths[0] / "config.yaml")
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        return None
    size = max(7, max(cfg.maze.train_sizes))
    if size % 2 == 0:
        size += 1
    spec = make_preset_maze(cfg, size, "hard", 501)
    frame_w = max(150, min(320, 1100 // max(len(policies), 1)))
    labels = [run.get("algo", "?") for run in runs]
    frames, _ = render_timeline(spec, policies, cfg, labels, cfg.viz.theme,
                                frame_w, 300, max_frames=120)
    write_timeline(frames, gif_path, gif_path.with_suffix(".png"))
    return gif_path


def compare_command(runs: list[str], out: str | None = None) -> int:
    root = Path.cwd() / "runs"
    summaries = load_summaries(runs, root)
    payload = compare_payload(summaries)
    out_dir = Path(out) if out else Path.cwd() / "posts" / "comparison"
    write_comparison(payload, out_dir, root)
    print(f"Comparação gerada em {out_dir}")
    return 0
