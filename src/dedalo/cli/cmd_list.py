import argparse

NAME = "list"
HELP = "Lista as runs registradas em runs/index.csv."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.set_defaults(_parser=p)


def run(args: argparse.Namespace) -> int:
    from dedalo.tracking.registry import list_runs
    return list_runs()
