"""facts.md: afirmações verificáveis, cada uma com número e origem nos dados."""

from dataclasses import asdict
from pathlib import Path

from dedalo.config.loader import load_saved_config
from dedalo.evaluation.aggregate import wilson_interval

RUNS = "runs"


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _ci(low: float, high: float) -> str:
    return f"IC95% {low * 100:.1f}–{high * 100:.1f}%"


def _cell_source(run_id: str) -> str:
    return f"`{RUNS}/{run_id}/summary_posts.json`, chave `benchmark.cells`"


def _summary_source(run_id: str, key: str) -> str:
    return f"`{RUNS}/{run_id}/summary_posts.json`, chave `{key}`"


def _preset_totals(run: dict, preset: str) -> tuple[int, int]:
    wins = total = 0
    for cell in run.get("benchmark", {}).get("cells", []):
        if str(cell.get("preset")) != preset:
            continue
        n = int(cell.get("n", 0))
        total += n
        wins += round(float(cell.get("success", 0.0)) * n)
    return wins, total


def _facts_generalization(payload: dict, lines: list[str]) -> None:
    for run in payload["runs"]:
        gen = run["generalization"]
        lines.append(
            f"- {run['algo']} teve sucesso de {_pct(gen.get('success_train_range'))} "
            f"na faixa de treino e {_pct(gen.get('success_unseen_larger'))} em tamanhos "
            f"maiores nunca vistos. Fonte: {_summary_source(run['run_id'], 'generalization')}."
        )
        for preset, size in sorted(gen.get("max_size_90", {}).items()):
            text = ("não atingiu 90% em nenhum tamanho"
                    if size is None else f"atingiu pelo menos 90% até {size}x{size}")
            lines.append(f"- {run['algo']} no preset {preset} {text}. "
                         f"Fonte: {_summary_source(run['run_id'], 'generalization.max_size_90')}.")


def _facts_cost(payload: dict, lines: list[str]) -> None:
    for run in payload["runs"]:
        cost = run["cost"]
        lines.append(
            f"- {run['algo']} custou {cost['duration_s']} s, {cost['env_steps']} "
            f"passos de ambiente, {cost['samples']} amostras e "
            f"{cost['expert_queries']} consultas ao especialista. Fonte: "
            f"{_summary_source(run['run_id'], 'cost')}."
        )


def _facts_best_preset(payload: dict, lines: list[str]) -> None:
    if len(payload["runs"]) < 2:
        return
    presets = sorted({str(cell.get("preset"))
                      for run in payload["runs"]
                      for cell in run["benchmark"].get("cells", [])})
    for preset in presets:
        stats = {}
        labels = {}
        for run in payload["runs"]:
            wins, total = _preset_totals(run, preset)
            if total:
                run_id = run["run_id"]
                stats[run_id] = (wins / total, *wilson_interval(wins, total), total)
                labels[run_id] = run["algo"]
        if len(stats) < 2:
            continue
        ordered = sorted(stats.items(), key=lambda item: item[1][0], reverse=True)
        best, second = ordered[0], ordered[1]
        best_algo, second_algo = labels[best[0]], labels[second[0]]
        if best[1][1] > second[1][2]:
            lines.append(
                f"- No preset {preset}, {best_algo} teve o maior sucesso agregado: "
                f"{best[1][0] * 100:.1f}% ({_ci(best[1][1], best[1][2])}, "
                f"n={best[1][3]}); o segundo foi {second_algo} com "
                f"{second[1][0] * 100:.1f}% ({_ci(second[1][1], second[1][2])}, "
                f"n={second[1][3]}). Fonte: {_cell_source(best[0])} e "
                f"{_cell_source(second[0])}."
            )
        else:
            lines.append(
                f"- No preset {preset}, a diferença entre {best_algo} e {second_algo} "
                f"não é conclusiva: os IC95% se sobrepõem "
                f"({best_algo} {_ci(best[1][1], best[1][2])}; "
                f"{second_algo} {_ci(second[1][1], second[1][2])}). "
                f"Fonte: {_cell_source(best[0])} e {_cell_source(second[0])}."
            )


def _flatten(data: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


def _facts_ablations(payload: dict, root: Path, lines: list[str]) -> None:
    configs = {}
    for run in payload["runs"]:
        path = root / run["run_id"] / "config.yaml"
        if not path.is_file():
            continue
        cfg = load_saved_config(path)
        name = run["algo"]
        if name in cfg.algo:
            configs[run["run_id"]] = (name, _flatten(asdict(cfg.algo[name])))
    ids = list(configs)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            name_a, cfg_a = configs[first]
            name_b, cfg_b = configs[second]
            if name_a != name_b:
                continue
            diff = [key for key in sorted(set(cfg_a) | set(cfg_b))
                    if cfg_a.get(key) != cfg_b.get(key)]
            if diff:
                details = "; ".join(f"{key}: {cfg_a.get(key)!r} -> {cfg_b.get(key)!r}"
                                    for key in diff[:8])
                lines.append(
                    f"- Ablação entre {first} e {second}: `algo.{name_a}` difere em "
                    f"{details}. Fonte: `runs/{first}/config.yaml` e "
                    f"`runs/{second}/config.yaml`."
                )


def facts_markdown(payload: dict, root: Path | None = None) -> str:
    root = Path(root) if root is not None else Path.cwd() / RUNS
    lines = [f"# Fatos verificáveis — benchmark v{payload['benchmark_version']}", ""]
    _facts_generalization(payload, lines)
    _facts_cost(payload, lines)
    _facts_best_preset(payload, lines)
    _facts_ablations(payload, root, lines)
    lines += ["", "Todos os números acima vêm dos arquivos citados; nenhum foi "
                  "reescrito manualmente."]
    return "\n".join(lines) + "\n"
