"""Implementação do comando `eval`."""

from dedalo.evaluation.evaluator import evaluate_run


def eval_command(args) -> int:
    summary = evaluate_run(args.run, args.suite, args.quick)
    gen = summary["generalization"]
    print(f"Suite: {summary['suite']} (v{summary['benchmark_version']}) | "
          f"{summary['n_episodes']} episódios")
    print(f"Sucesso geral: {_fmt(gen['success_train_range'])} na faixa de treino | "
          f"{_fmt(gen['success_unseen_larger'])} em tamanhos maiores | "
          f"gap={_fmt(gen['generalization_gap'])}")
    print(f"\n{'size':>6} {'preset':>8} {'n':>5} {'sucesso':>8} "
          f"{'IC95%':>16} {'spl':>6} {'razao':>6}")
    for cell in summary["cells"]:
        ci = f"[{cell['ci_low']:.2f}, {cell['ci_high']:.2f}]"
        ratio = cell["path_ratio"]
        print(f"{cell['size']:>6} {cell['preset']:>8} {cell['n']:>5} "
              f"{cell['success'] * 100:>7.1f}% {ci:>16} {cell['spl']:>6.3f} "
              f"{'—' if ratio is None else f'{ratio:.2f}':>6}")
    return 0


def _fmt(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"
