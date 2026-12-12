import argparse

NAME = "watch-train"
HELP = "Abre a janela ao vivo de uma run em andamento."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("run", help="identificador da run (ex.: 003_ppo_shaping)")


def run(args: argparse.Namespace) -> int:
    from dedalo.viz.live_view import watch_train
    return watch_train(args.run)
