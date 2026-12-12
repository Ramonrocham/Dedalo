import argparse

NAME = "record"
HELP = "Gera os replays/GIFs padrão de uma run."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("run", help="identificador da run")
    p.add_argument("--quick", action="store_true",
                   help="gera só os replays menores (útil em smoke)")


def run(args: argparse.Namespace) -> int:
    from dedalo.viz.record_command import record_command
    return record_command(args.run, quick=args.quick)
