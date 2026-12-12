import argparse

NAME = "maze"
HELP = "Pré-visualiza um labirinto gerado e suas métricas estruturais."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("--size", type=int, default=21, help="lado da grade (ímpar)")
    p.add_argument("--preset", choices=["easy", "medium", "hard"], default="medium",
                   help="preset de dificuldade")
    p.add_argument("--seed", type=int, default=0, help="seed do labirinto")


def run(args: argparse.Namespace) -> int:
    from dedalo.cli.cmd_maze_impl import maze_command
    return maze_command(args)
