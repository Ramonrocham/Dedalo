"""Ponto de entrada da CLI. Todos os textos de ajuda em português."""

import argparse
import sys

from dedalo.cli import (
    cmd_compare,
    cmd_eval,
    cmd_list,
    cmd_maze,
    cmd_posts,
    cmd_record,
    cmd_report,
    cmd_train,
    cmd_watch,
    cmd_watch_train,
)

COMMANDS = [
    cmd_train,
    cmd_watch_train,
    cmd_watch,
    cmd_eval,
    cmd_record,
    cmd_compare,
    cmd_report,
    cmd_posts,
    cmd_list,
    cmd_maze,
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dedalo",
        description="Dédalo: três famílias de aprendizado no mesmo agente de labirinto.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="comando")
    for module in COMMANDS:
        module.add_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = next(m for m in COMMANDS if m.NAME == args.command)
    try:
        return int(handler.run(args) or 0)
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.", file=sys.stderr)
        return 130
