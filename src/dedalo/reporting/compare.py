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
    lines += ["", "## Falhas", ""]
    for run in payload["runs"]:
        failures = run.get("failures") or {}
        text = ", ".join(f"{key}: {value:.1%}" for key, value in failures.items())
        lines.append(f"- **{run['algo']}**: {text or '_sem dados_'}")
    lines += ["", "## Arquivos", "",
              "Os números exatos e os intervalos de confiança estão em "
              "`comparison.json` e nos `summary_posts.json` de cada run."]
    return "\n".join(lines) + "\n"


def write_comparison(payload: dict, out_dir: Path) -> None:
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


def compare_command(runs: list[str], out: str | None = None) -> int:
    root = Path.cwd() / "runs"
    summaries = load_summaries(runs, root)
    payload = compare_payload(summaries)
    out_dir = Path(out) if out else Path.cwd() / "posts" / "comparison"
    write_comparison(payload, out_dir)
    print(f"Comparação gerada em {out_dir}")
    return 0
