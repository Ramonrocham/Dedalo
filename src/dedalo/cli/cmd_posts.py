import argparse

NAME = "posts"
HELP = "Monta o pacote de posts a partir de runs avaliadas."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("runs", nargs="+", help="duas ou mais runs")
    p.add_argument("--out", help="diretório de saída (padrão: posts/pacote)")


def run(args: argparse.Namespace) -> int:
    from dedalo.reporting.posts import posts_command
    return posts_command(args.runs, args.out)
