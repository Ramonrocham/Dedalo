import argparse

NAME = "watch"
HELP = "Mostra o agente de uma run treinada jogando em um labirinto novo."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("run", help="identificador da run (ex.: 003_ppo_shaping)")
    p.add_argument("--model", default="best",
                   help="checkpoint: best, final, live ou ckpt_p050")
    p.add_argument("--size", type=int, help="lado do labirinto")
    p.add_argument("--preset", choices=["easy", "medium", "hard"], help="dificuldade")
    p.add_argument("--seed", type=int, help="seed do labirinto")
    p.add_argument("--speed", type=float, default=8.0, help="passos por segundo")
    p.add_argument("--theme", help="tema visual (neon, paper, terminal)")
    p.add_argument("--record", metavar="ARQ.gif", help="grava a sessão em GIF/MP4")


def run(args: argparse.Namespace) -> int:
    from dedalo.viz.player import watch_run
    return watch_run(args)
