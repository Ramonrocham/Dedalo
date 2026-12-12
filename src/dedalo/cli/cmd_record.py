import argparse

NAME = "record"
HELP = "Gera os replays/GIFs padrão de uma run."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("run", help="identificador da run")


def run(args: argparse.Namespace) -> int:
    from dedalo.viz.record_command import record_command
    return record_command(args.run)
