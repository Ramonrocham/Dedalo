import argparse

NAME = "report"
HELP = "Regenera summary.md, summary_posts.json e gráficos de uma run."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("run", help="identificador da run")


def run(args: argparse.Namespace) -> int:
    from dedalo.reporting.summary import report_command
    return report_command(args.run)
