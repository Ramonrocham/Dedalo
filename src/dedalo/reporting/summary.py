"""summary.md e summary_posts.json de uma run, a partir dos arquivos gravados."""

import json
from dataclasses import asdict
from pathlib import Path

from dedalo.config.loader import load_saved_config
from dedalo.reporting import plots
from dedalo.tracking.run_dir import resolve_run


def read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _downsample(curve: list[dict], limit: int = 50) -> list[dict]:
    if len(curve) <= limit:
        return curve
    stride = max(1, len(curve) // limit)
    sampled = curve[::stride]
    if sampled[-1] is not curve[-1]:
        sampled.append(curve[-1])
    return sampled


def learning_curve(records: list[dict], limit: int = 50) -> list[dict]:
    curve = [{"step": record.get("step", 0), "t": record.get("t", 0.0),
              "val_success": record.get("val_success_overall", 0.0)}
             for record in records if record.get("kind") == "val"]
    return _downsample(curve, limit)


def build_summary(run_path: Path) -> dict:
    manifest = read_json(run_path / "manifest.json", {})
    cfg = load_saved_config(run_path / "config.yaml")
    algo = manifest.get("algo") or next(iter(cfg.algo), "")
    eval_summary = read_json(run_path / "eval" / "final_summary.json", {})
    records = read_jsonl(run_path / "metrics.jsonl")
    media = sorted(str(path.relative_to(run_path)).replace("\\", "/")
                   for path in (run_path / "replays").glob("*") if path.is_file())
    cells = eval_summary.get("cells", [])
    generalization = eval_summary.get("generalization", {})
    failures = eval_summary.get("failures", {})
    modes = eval_summary.get("modes", {})
    success_overall = (modes.get("deterministic") or {}).get("success_overall")
    if success_overall is None and cells:
        total = sum(cell.get("n", 0) for cell in cells)
        success_overall = (sum(cell["success"] * cell.get("n", 0)
                               for cell in cells) / total) if total else None
    algo_cfg = asdict(cfg.algo[algo]) if algo in cfg.algo else {}
    cost = {
        "duration_s": manifest.get("duration_s") or 0.0,
        "env_steps": manifest.get("env_steps_total") or 0,
        "samples": manifest.get("samples_total") or 0,
        "expert_queries": manifest.get("expert_queries_total") or 0,
    }
    setup = {
        "model_preset": manifest.get("model_preset"),
        "n_params": manifest.get("n_params"),
        "obs_version": manifest.get("obs_version", cfg.obs.version),
        "action_masking": manifest.get("action_masking", cfg.env.action_masking),
        "window": f"{2 * cfg.env.window_radius + 1}x{2 * cfg.env.window_radius + 1}",
        "train_sizes": list(cfg.maze.train_sizes),
        "seed": manifest.get("seed"),
        "hardware": _hardware_text(manifest.get("hardware")),
    }
    return {
        "run_id": manifest.get("run_id", run_path.name),
        "algo": algo,
        "tag": manifest.get("tag", ""),
        "status": manifest.get("status"),
        "setup": setup,
        "cost": cost,
        "hyperparameters": {"algo": algo_cfg, "env": asdict(cfg.env),
                            "model": asdict(cfg.model), "curriculum": asdict(cfg.curriculum)},
        "learning_curve": learning_curve(records),
        "benchmark": {"suite": eval_summary.get("suite"),
                      "benchmark_version": eval_summary.get("benchmark_version"),
                      "cells": cells,
                      "success_overall": success_overall,
                      "modes": modes},
        "identity": eval_summary.get("identity", {}),
        "generalization": generalization,
        "failures": failures,
        "media": media,
    }


def _hardware_text(hardware) -> str:
    if isinstance(hardware, dict):
        cpu = hardware.get("cpu") or hardware.get("processor") or "?"
        cores = hardware.get("cores") or hardware.get("logical_cores") or "?"
        ram = hardware.get("ram_gb") or hardware.get("ram") or "?"
        return f"{cpu} | {cores} núcleos | {ram} GB | {hardware.get('os', '?')}"
    return str(hardware or "")


def summary_markdown(summary: dict) -> str:
    lines = [
        f"# Run {summary['run_id']}", "",
        f"- algoritmo: **{summary['algo']}**",
        f"- tag: `{summary['tag']}` | status: `{summary.get('status')}`",
        f"- rede: `{summary['setup']['model_preset']}` "
        f"({summary['setup']['n_params']} parâmetros) | janela {summary['setup']['window']}",
        f"- observação: v{summary['setup'].get('obs_version', 1)} | "
        f"máscara: {summary['setup'].get('action_masking')}",
        f"- treino em tamanhos: {summary['setup']['train_sizes']} | seed {summary['setup']['seed']}",
        "", "## Custo", "",
        f"- duração: {summary['cost']['duration_s']} s",
        f"- passos de ambiente: {summary['cost']['env_steps']}",
        f"- amostras: {summary['cost']['samples']}",
        f"- consultas ao especialista: {summary['cost']['expert_queries']}",
        "", "## Curva de validação", "",
    ]
    curve = summary.get("learning_curve", [])
    if curve:
        lines.append(f"- {len(curve)} pontos; primeiro {curve[0]['val_success']:.3f}, "
                     f"último {curve[-1]['val_success']:.3f}")
    else:
        lines.append("- sem validações registradas")
    lines += ["", "## Benchmark", ""]
    cells = summary.get("benchmark", {}).get("cells", [])
    if cells:
        lines.append("| tamanho | preset | n | sucesso | IC95% | spl | razão |")
        lines.append("|---:|---|---:|---:|---|---:|---:|")
        for cell in cells:
            ratio = "—" if cell.get("path_ratio") is None else f"{cell['path_ratio']:.2f}"
            lines.append(f"| {cell['size']} | {cell['preset']} | {cell['n']} | "
                         f"{cell['success'] * 100:.1f}% | "
                         f"[{cell['ci_low']:.2f}, {cell['ci_high']:.2f}] | "
                         f"{cell['spl']:.3f} | {ratio} |")
    else:
        lines.append("_Benchmark ainda não avaliado._")
    modes = summary.get("benchmark", {}).get("modes", {})
    if modes:
        lines += ["", "| modo | episódios | sucesso |", "|---|---:|---:|"]
        for mode, data in modes.items():
            lines.append(f"| {mode} | {data.get('n_episodes', 0)} | "
                         f"{_pct(data.get('success_overall'))} |")
    gen = summary.get("generalization", {})
    lines += ["", "## Generalização", ""]
    lines.append(f"- faixa de treino: {_pct(gen.get('success_train_range'))}")
    lines.append(f"- tamanhos maiores nunca vistos: {_pct(gen.get('success_unseen_larger'))}")
    lines.append(f"- tamanhos menores nunca vistos: {_pct(gen.get('success_unseen_smaller'))}")
    lines.append(f"- generalization_gap: {_pct(gen.get('generalization_gap'))}")
    lines.append(f"- max_size_90: {gen.get('max_size_90', {})}")
    lines.append(f"- max_size_50: {gen.get('max_size_50', {})}")
    lines += ["", "## Falhas", ""]
    failures = summary.get("failures") or {}
    if failures:
        lines.append(", ".join(f"{key}: {value:.1%}" for key, value in failures.items()))
    else:
        lines.append("_sem dados de falha._")
    lines += ["", "## Mídias", ""]
    lines += [f"- `{item}`" for item in summary.get("media", [])] or ["_nenhuma_"]
    return "\n".join(lines) + "\n"


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def write_summary(run_path: Path, summary: dict) -> None:
    (run_path / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    (run_path / "summary_posts.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def report_command(run: str) -> int:
    root = Path.cwd() / "runs"
    run_path = resolve_run(root, run)
    summary = build_summary(run_path)
    write_summary(run_path, summary)
    plots_dir = run_path / "plots"
    records = read_jsonl(run_path / "metrics.jsonl")
    plots.plot_learning_curve(records, plots_dir / "learning_curve.png", summary["run_id"])
    plots.plot_success_by_size(summary["benchmark"]["cells"],
                               plots_dir / "success_by_size.png", summary["run_id"])
    plots.plot_heatmap(summary["benchmark"]["cells"],
                       plots_dir / "heatmap.png", summary["run_id"])
    plots.plot_failures(summary.get("failures", {}),
                        plots_dir / "failures.png", summary["run_id"])
    print(f"Relatório gerado em {run_path}")
    return 0
