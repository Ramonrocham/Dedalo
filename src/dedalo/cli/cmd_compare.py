import argparse

NAME = "compare"
HELP = "Compara runs avaliadas no mesmo benchmark."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("runs", nargs="+", help="duas ou mais runs")
    p.add_argument("--out", help="diretório de saída (padrão: posts/comparison)")


def run(args: argparse.Namespace) -> int:
    from dedalo.reporting.compare import compare_command
    return compare_command(args.runs, args.out)
