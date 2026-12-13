import argparse

NAME = "train"
HELP = "Treina um algoritmo e cria uma pasta em runs/."


def add_parser(sub) -> None:
    p = sub.add_parser(NAME, help=HELP, description=HELP)
    p.add_argument("--algo", required=True, choices=["bc", "dagger", "ppo", "evolution"],
                   help="algoritmo de treino")
    p.add_argument("--config", action="append",
                   help="YAML extra mesclado sobre a config do algoritmo (pode repetir)")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="CHAVE=VALOR", help="sobrescreve um valor da config")
    p.add_argument("--tag", help="rótulo livre incluído no nome da run")
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="seed do treino")
    seeds.add_argument("--seeds", type=int, nargs="+",
                       help="treina uma run para cada seed (ex.: --seeds 0 1 2)")
    p.add_argument("--watch", action="store_true", help="abre a janela ao vivo")
    p.add_argument("--resume", metavar="RUN", help="retoma o treino de uma run existente")
    p.add_argument("--init-from", metavar="RUN", dest="init_from",
                   help="inicializa os pesos a partir de outra run")
    p.add_argument("--no-post", action="store_true",
                   help="não avaliar no benchmark nem gerar relatório/replays ao final")


def run(args: argparse.Namespace) -> int:
    from dedalo.cli.cmd_train_impl import train_command
    return train_command(args)
