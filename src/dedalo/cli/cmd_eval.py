import argparse

NAME = "eval"
HELP = "Avalia uma run no benchmark (completo ou rápido)."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("run", help="identificador da run")
    p.add_argument("--suite", help="suite de avaliação (padrão: benchmark da config)")
    p.add_argument("--quick", action="store_true", help="20 episódios por célula")


def run(args: argparse.Namespace) -> int:
    from dedalo.cli.cmd_eval_impl import eval_command
    return eval_command(args)
