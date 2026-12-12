# Dédalo: três jeitos de ensinar o mesmo agente a resolver labirintos

Especificação para o opencode implementar. Leia o arquivo inteiro antes de escrever código. Implemente por etapas (seção 17), uma de cada vez, rodando os testes ao fim de cada etapa.

---

## 1. Visão geral

Um agente controla um ponto em um labirinto gerado proceduralmente. Ele só enxerga uma janela local ao redor de si, a direção relativa até a saída e a própria memória de células visitadas. A mesma rede neural, com a mesma observação, é treinada de **três famílias** de algoritmos:

| Família | Algoritmos (nome na CLI) | Tipo de aprendizado |
|---|---|---|
| Imitação | `bc` (Behavior Cloning), `dagger` (DAgger) | Supervisionado (um especialista BFS/A* ensina) |
| Reforço | `ppo` | Reforço (recompensa, sem especialista) |
| Evolução | `evolution` | Neuroevolução por gerações (algoritmo genético, sem gradiente) |

Objetivos do projeto:

1. Comparar as famílias de forma justa (mesma rede, mesma observação, mesmo benchmark).
2. Medir **generalização**: treinar em labirintos pequenos/médios e testar em labirintos muito maiores, muito menores, mais abertos e mais enganosos, sem retreinar.
3. Ser **visual**: dar para assistir o treinamento ao vivo e assistir o agente jogando depois de treinado, com estética procedural simples.
4. Registrar **tudo** de cada treino em uma pasta própria, de forma que os dados sirvam de base confiável para uma série de posts (seção 15).
5. Código separado em arquivos pequenos, cada um com uma responsabilidade. Treinar de novo nunca exige editar código, só configuração.

Observação sobre honestidade: não existe garantia de qual família vence. O projeto deve **medir e relatar**, não confirmar uma hipótese. Nenhum texto gerado automaticamente pode afirmar que um método vence sem que os números mostrem isso.

---

## 2. Princípios de engenharia

- **Uma responsabilidade por arquivo.** Máximo de ~250 linhas por arquivo e ~50 linhas por função. Se passar disso, dividir.
- **Nenhum hiperparâmetro no código.** Tudo vem de YAML (seção 10). Valores padrão ficam em `configs/default.yaml`, nunca espalhados.
- **Algoritmos não conhecem a visualização.** Nenhum módulo de treino importa `pygame`. A janela ao vivo é um processo separado que lê os arquivos da pasta da run (seção 14).
- **Todos os algoritmos usam a mesma interface** (seção 9.0) e produzem o mesmo formato de checkpoint (seção 8).
- **Reprodutibilidade:** toda run guarda config resolvida, seeds, versões de bibliotecas, hash do commit git (se houver) e hardware.
- **Idioma:** identificadores (módulos, funções, classes, chaves de config e de JSON/CSV) em inglês. Textos para humanos (help da CLI, logs, `summary.md`, rótulos de gráficos, mensagens da janela) em português do Brasil.
- **Sem GPU:** a máquina alvo é CPU (Ryzen, Linux Mint, GPU AMD sem CUDA). `device: cpu` por padrão. Não escrever nada específico de CUDA.

---

## 3. Stack e ambiente

- Python 3.10+.
- Dependências: `numpy`, `torch` (build CPU), `gymnasium`, `stable-baselines3`, `pygame`, `matplotlib`, `pyyaml`, `imageio` (+ `imageio-ffmpeg` opcional para mp4), `pytest`, `rich` (progresso no terminal).
- CLI com `argparse` (subcomandos). Nada de frameworks de CLI extras.
- `requirements.txt` com instrução em comentário para instalar torch CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- `Makefile` com alvos: `setup`, `test`, `smoke` (treina cada algoritmo com `configs/smoke.yaml` em < 1 min), `train-all` (roda os 4 algoritmos em sequência com as configs padrão), `report`.
- `.gitignore` deve ignorar `runs/`, `posts/`, `.venv/`, `__pycache__/`.

---

## 4. Estrutura de pastas

```
dedalo/
├── PROJETO.md
├── README.md
├── Makefile
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── default.yaml          # tudo que é comum + valores padrão
│   ├── bc.yaml               # só o que difere do default
│   ├── dagger.yaml
│   ├── ppo.yaml
│   ├── evolution.yaml
│   ├── smoke.yaml            # versão minúscula para testes (< 1 min por algoritmo)
│   └── suites.yaml           # definição das suites de validação e benchmark
├── src/dedalo/
│   ├── __init__.py
│   ├── __main__.py           # python -m dedalo ...
│   ├── cli/
│   │   ├── main.py           # parser principal e despacho
│   │   ├── cmd_train.py
│   │   ├── cmd_watch.py
│   │   ├── cmd_watch_train.py
│   │   ├── cmd_eval.py
│   │   ├── cmd_record.py
│   │   ├── cmd_compare.py
│   │   ├── cmd_report.py
│   │   └── cmd_list.py
│   ├── config/
│   │   ├── schema.py         # dataclasses tipadas de toda a configuração
│   │   ├── loader.py         # carrega YAML, mescla default + específico + --set
│   │   └── seeds.py          # faixas de seed disjuntas (train / val / benchmark)
│   ├── maze/
│   │   ├── generator.py      # dfs, prim, braid, abertura de paredes
│   │   ├── start_goal.py     # escolha de início e saída
│   │   ├── solver.py         # BFS: mapa de distâncias, caminho ótimo, ação do especialista
│   │   ├── metrics.py        # métricas estruturais de dificuldade
│   │   ├── transforms.py     # rotações/espelhos (8 simetrias) para augmentação
│   │   ├── presets.py        # presets easy/medium/hard -> parâmetros do gerador
│   │   └── curriculum.py     # amostrador de labirintos (com currículo opcional)
│   ├── env/
│   │   ├── core.py           # MazeEnvCore: dinâmica em numpy, um labirinto
│   │   ├── observation.py    # constrói a observação (janela + vetor)
│   │   ├── rewards.py        # recompensa e shaping
│   │   ├── gym_env.py        # wrapper gymnasium (usado pelo PPO)
│   │   └── batch_runner.py   # N labirintos em lockstep, forward batelado
│   ├── models/
│   │   ├── encoder.py        # CNN da janela + MLP do vetor
│   │   ├── policy_net.py     # PolicyNet: encoder + cabeça de política (+ valor)
│   │   ├── presets.py        # tiny / small / medium
│   │   └── checkpoint.py     # salvar/carregar (formato único)
│   ├── algorithms/
│   │   ├── base.py           # interface Algorithm
│   │   ├── registry.py       # nome -> classe
│   │   ├── imitation/
│   │   │   ├── dataset.py    # coleta de demonstrações e buffer de dados
│   │   │   ├── bc.py
│   │   │   └── dagger.py
│   │   ├── ppo/
│   │   │   ├── ppo_train.py  # monta e roda o SB3
│   │   │   ├── sb3_adapter.py# extrator de features que reutiliza o Encoder
│   │   │   ├── sb3_export.py # converte modelo SB3 -> PolicyNet padrão
│   │   │   └── callbacks.py  # logging/validação/checkpoints via tracker
│   │   └── evolution/
│   │       ├── genome.py     # PolicyNet <-> vetor plano de pesos
│   │       ├── operators.py  # seleção, cruzamento, mutação
│   │       ├── fitness.py    # fitness de um indivíduo
│   │       ├── parallel.py   # avaliação em múltiplos processos
│   │       └── evolution.py  # laço de gerações
│   ├── tracking/
│   │   ├── run_dir.py        # cria runs/NNN_algo_tag/ e subpastas
│   │   ├── tracker.py        # API única usada pelos algoritmos
│   │   ├── manifest.py       # manifest.json (hardware, versões, status)
│   │   ├── system_info.py
│   │   └── registry.py       # runs/index.csv
│   ├── evaluation/
│   │   ├── suites.py         # gera labirintos determinísticos das suites
│   │   ├── evaluator.py      # roda política em uma suite
│   │   ├── episode_metrics.py# métricas por episódio
│   │   ├── aggregate.py      # agregação por tamanho x preset, IC de Wilson
│   │   └── failure_analysis.py
│   ├── viz/
│   │   ├── theme.py          # paletas
│   │   ├── procedural.py     # texturas/ruído procedural das células
│   │   ├── maze_renderer.py  # desenha labirinto + agente em uma Surface
│   │   ├── charts_panel.py   # sparklines e texto de métricas em pygame
│   │   ├── player.py         # laço de reprodução de um episódio (janela)
│   │   ├── live_view.py      # janela de acompanhamento do treino
│   │   ├── recorder.py       # renderização offscreen -> gif/mp4
│   │   └── timeline.py       # mesmo labirinto resolvido por vários checkpoints
│   └── reporting/
│       ├── plots.py          # gráficos matplotlib (tema escuro)
│       ├── summary.py        # summary.md e summary_posts.json de uma run
│       ├── compare.py        # comparação entre runs
│       └── facts.py          # facts.md: afirmações verificáveis com origem nos dados
├── tests/
├── runs/                     # gerado, ignorado pelo git
└── posts/                    # gerado, ignorado pelo git
```

---

## 5. Responsabilidade de cada módulo (resumo)

Cada arquivo faz só o que está na tabela. Se uma função não encaixa, criar arquivo novo em vez de inflar um existente.

| Módulo | Faz | Não faz |
|---|---|---|
| `maze/generator.py` | Gera a grade (matriz de paredes) | Escolher início/saída, calcular dificuldade |
| `maze/solver.py` | BFS, distâncias, caminho ótimo, ação ótima de qualquer célula | Gerar labirinto |
| `env/core.py` | Dinâmica: posição, passo, colisão, visitas | Recompensa, observação, gym |
| `env/observation.py` | Montar janela e vetor | Dinâmica |
| `env/rewards.py` | Recompensa e shaping | Dinâmica |
| `env/batch_runner.py` | Rodar muitos episódios em paralelo com forward batelado | Treinar |
| `models/*` | Rede e checkpoint | Qualquer lógica de algoritmo |
| `algorithms/*` | Cada algoritmo de treino | Desenhar, salvar arquivos diretamente (usam o `tracker`) |
| `tracking/*` | Pasta da run, logs, manifesto | Treinar |
| `evaluation/*` | Medir políticas em suites | Treinar, desenhar |
| `viz/*` | Desenhar, janelas, gravação | Treinar, medir |
| `reporting/*` | Gráficos, resumos, comparações | Treinar, desenhar labirintos |

---

## 6. Labirinto

### 6.1 Representação

- Grade quadrada de lado **ímpar** `size` (ex.: 7, 11, 15, 21, 31, 41, 61). Células `1` = parede, `0` = livre. A borda é sempre parede.
- "Tamanho" em toda a documentação e nos relatórios significa esse lado da grade.

### 6.2 Geração (`maze/generator.py`)

Parâmetros: `algorithm` (`dfs` | `prim`), `braid` (0 a 1), `open_walls` (0 a 1), `seed`.

- `dfs` (backtracker): corredores longos, poucos ramos, caminho ótimo sinuoso.
- `prim`: muitos becos curtos, mais enganoso para quem só olha a direção da saída.
- `braid`: fração dos becos sem saída que são abertos, criando ciclos. `0` = labirinto perfeito (um único caminho entre quaisquer duas células).
- `open_walls`: fração de paredes internas removidas aleatoriamente, criando áreas abertas (mais simples).
- Garantias (testar): conexo, borda sólida, determinístico dado o `seed`, labirinto perfeito quando `braid=0` e `open_walls=0`.

### 6.3 Início e saída (`maze/start_goal.py`)

Parâmetro `min_dist_frac` (padrão 0.6): a saída fica a pelo menos essa fração da maior distância BFS possível a partir do início. Garante problemas de verdade em qualquer tamanho.

### 6.4 Presets de dificuldade (`maze/presets.py`)

Definidos em `configs/default.yaml` (seção `maze.presets`), não no código:

| Preset | algorithm | braid | open_walls | Ideia |
|---|---|---|---|---|
| `easy` | misto dfs/prim | 0.6 | 0.15 | Muitos ciclos e espaço aberto |
| `medium` | misto dfs/prim | 0.25 | 0.0 | Alguns ciclos |
| `hard` | misto dfs/prim | 0.0 | 0.0 | Perfeito, único caminho, muitos becos |

### 6.5 Métricas estruturais (`maze/metrics.py`)

Para cada labirinto, calcular e guardar: `dead_end_density` (becos / células livres), `detour_ratio` (comprimento do caminho ótimo / distância Manhattan início-saída), `optimal_length`, `free_cells`, `loop_count` (ciclos independentes = arestas − nós + 1 do grafo de células livres), `trap_score` (fração dos passos de um caminho guloso "sempre reduzir distância euclidiana" que termina preso, calculada por simulação determinística curta). Esses números entram nos relatórios para que "difícil" seja um fato medido e não só um rótulo.

### 6.6 Simetrias (`maze/transforms.py`)

As 8 simetrias do quadrado (4 rotações x espelho) aplicadas ao labirinto, início e saída. Usadas para augmentação no BC/DAgger e testes de equivariância.

### 6.7 Amostrador e currículo (`maze/curriculum.py`)

`MazeSampler(cfg, rng)` devolve labirintos de treino sorteando `size`, preset e algoritmo da distribuição de treino. Currículo opcional (`curriculum.enabled`): começa com tamanhos pequenos e libera estágios maiores quando a taxa de sucesso recente passa de `advance_threshold`. Estágios definidos na config. Usado por DAgger, PPO e evolução.

---

## 7. Ambiente e observação

### 7.1 Dinâmica (`env/core.py`)

- Ações: `0=cima, 1=direita, 2=baixo, 3=esquerda`. Andar contra parede = fica parado (conta como passo).
- Termina ao chegar na saída. Trunca em `max_steps = max(min_steps, steps_factor * optimal_length)` (padrão `steps_factor: 10`, `min_steps: 100`).
- O core guarda o mapa de visitas do episódio (contagem por célula), última ação, passos, colisões, entradas em beco.
- Implementação em numpy, sem gym. É a base de tudo (gym wrapper, batch runner, avaliador).

### 7.2 Observação (`env/observation.py`)

Independente do tamanho do labirinto (é isso que permite generalizar):

- `window`: tensor `(3, 2r+1, 2r+1)` centrado no agente, `r = window_radius` (padrão 3, janela 7x7).
  - canal 0: parede (fora do mapa conta como parede)
  - canal 1: visitas na célula (`min(contagem, 4) / 4`)
  - canal 2: marcador da saída, se ela estiver dentro da janela
- `vec`: vetor de 7 posições: direção unitária até a saída `(dy, dx)/dist` (2), `log1p(dist)/log1p(100)` limitado a 1.5 (1), última ação em one-hot (4).
- **Proibido** incluir coordenadas absolutas, tamanho do labirinto ou qualquer informação do BFS na observação. Teste obrigatório: shapes idênticos em tamanhos 7 e 61.

### 7.3 Recompensa (`env/rewards.py`)

Usada pelo PPO (e como parte do fitness da evolução, seção 9.4):

| Evento | Valor padrão |
|---|---|
| Chegar na saída | `+1.0` |
| Cada passo | `-0.005` |
| Bater na parede | `-0.02` |
| Entrar em célula já visitada | `-0.01` |
| Shaping `bfs_potential` | `F = gamma * Phi(s') - Phi(s)`, `Phi(s) = -shaping_scale * d_bfs(s)`, `shaping_scale: 0.02` |

`shaping.mode`: `none` | `bfs_potential`. O shaping por potencial não altera a política ótima, mas usa a distância BFS (informação privilegiada, **só durante o treino**, nunca na observação). Isso precisa constar no relatório. Rodar PPO com `none` e com `bfs_potential` é um experimento de ablação planejado para os posts.

### 7.4 Execução em lote (`env/batch_runner.py`)

`BatchRunner(policy, mazes, ...)` roda N episódios em lockstep, fazendo um único forward batelado da política por passo e removendo episódios terminados. Retorna as trajetórias e métricas por episódio. É usado por avaliação, DAgger, evolução e gravação. Sem isso a avaliação em 61x61 fica lenta demais.

---

## 8. Modelo e checkpoint

- `Encoder`: Conv(3→C1, 3x3, pad 1) → ReLU → Conv(C1→C2, 3x3, pad 1) → ReLU → flatten → Linear(→H) → ReLU; o `vec` passa por Linear(7→32) → ReLU; concatena e passa por Linear(→H) → ReLU.
- `PolicyNet`: `Encoder` + cabeça de política `Linear(H→4)` (+ cabeça de valor `Linear(H→1)`, usada só pelo PPO).
- Presets de tamanho (`models/presets.py`, valores iniciais; ajustar para chegar nas ordens de grandeza):

| Preset | C1 | C2 | H | Parâmetros (ordem de grandeza) |
|---|---|---|---|---|
| `tiny` | 8 | 8 | 32 | ~10 mil |
| `small` | 16 | 16 | 64 | ~50 mil |
| `medium` | 32 | 32 | 128 | ~200 mil |

- **Padrão: `small` para os quatro algoritmos**, para a comparação ser "mesmo cérebro, três jeitos de treinar". Contar e registrar o número de parâmetros.
- Checkpoint único (`models/checkpoint.py`): arquivo `.pt` com `{"format_version", "arch": {...}, "state_dict", "meta": {algo, step, val_metrics, config_hash}}`. Carregar só exige o arquivo, sem a config original.
- Interface de política usada por avaliação/visualização:

```python
class Policy(Protocol):
    def act(self, obs: dict[str, np.ndarray], deterministic: bool = True) -> np.ndarray: ...
```

- O PPO via SB3 deve ser **exportado** para `PolicyNet` padrão (`sb3_export.py`). Teste obrigatório: os logits do modelo exportado batem com os do SB3 (tolerância 1e-5) em observações aleatórias.

---

## 9. Algoritmos

### 9.0 Interface (`algorithms/base.py`)

```python
class Algorithm(ABC):
    name: str
    def __init__(self, cfg: Config, tracker: Tracker, rng: np.random.Generator): ...
    @abstractmethod
    def train(self) -> None: ...            # laço completo, usa o tracker para tudo
    @abstractmethod
    def current_policy(self) -> PolicyNet: ...  # snapshot para validação e visualização
```

Contrato com o `Tracker` (seção 12): a cada intervalo configurado o algoritmo chama `tracker.log(...)`, `tracker.maybe_validate(policy, step)`, `tracker.save_live(policy)` e `tracker.save_checkpoint(policy, tag)`. Nenhum algoritmo escreve arquivos por conta própria. Ctrl+C deve salvar checkpoint e marcar a run como `interrupted`.

### 9.1 `bc` (Behavior Cloning)

O especialista é o BFS: dado qualquer estado, a ação ótima é o passo para o vizinho com menor distância até a saída (empates desfeitos de forma determinística por seed).

| Parâmetro | Padrão | Observação |
|---|---|---|
| `n_mazes` | 8000 | Labirintos de demonstração |
| `noise_eps` | 0.1 | Na coleta, com prob. `eps` o agente executa ação aleatória mas o rótulo continua sendo a ação do especialista (reduz erro composto) |
| `augment` | true | Simetrias do quadrado aplicadas por labirinto |
| `epochs` | 10 | |
| `batch_size` | 512 | |
| `lr` | 1e-3 | AdamW, cosine decay |
| `weight_decay` | 1e-4 | |
| `val_every_epochs` | 1 | Validação nas suites de validação |

Registrar: tamanho do dataset (amostras), tempo de coleta, loss e acurácia de ação por época, acurácia por tamanho.

### 9.2 `dagger`

Começa de um BC curto (ou `init_from: <run>`), depois itera: roda a política atual (misturada com o especialista com probabilidade `beta`), **rotula todos os estados visitados** com a ação do especialista, agrega ao dataset e retreina.

| Parâmetro | Padrão |
|---|---|
| `iterations` | 15 |
| `episodes_per_iter` | 300 |
| `beta0` / `beta_decay` | 1.0 / 0.5 (beta_i = beta0 * decay^i) |
| `epochs_per_iter` | 3 |
| `buffer_max` | 1_500_000 amostras |
| `rollout_steps_factor` | 6 (corta episódios em laço) |
| `lr`, `batch_size`, `weight_decay` | herdados do BC |

Registrar por iteração: beta, taxa de sucesso da política nos rollouts, tamanho do buffer, loss, número de consultas ao especialista.

### 9.3 `ppo` (reforço)

Via `stable-baselines3`, com extrator de features que reutiliza o `Encoder` e `net_arch` vazio (cabeças lineares), para exportar para `PolicyNet`.

| Parâmetro | Padrão |
|---|---|
| `total_timesteps` | 2_000_000 |
| `n_envs` | 8 (processos, `SubprocVecEnv`) |
| `n_steps` | 256 |
| `batch_size` | 512 |
| `n_epochs` | 4 |
| `lr` | 3e-4 (linear decay) |
| `gamma` / `gae_lambda` | 0.995 / 0.95 |
| `clip_range` | 0.2 |
| `ent_coef` | 0.01 |
| `vf_coef` | 0.5 |
| `shaping.mode` | `bfs_potential` |
| `curriculum.enabled` | true |

Registrar: recompensa média, comprimento médio de episódio, taxa de sucesso no treino, entropia, KL aproximado, fração de clip, variância explicada, loss de política e de valor, passos por segundo.

### 9.4 `evolution` (neuroevolução, "por gerações")

Algoritmo genético sobre o vetor plano de pesos da mesma `PolicyNet`. Ações escolhidas por argmax (determinístico). Sem gradiente.

| Parâmetro | Padrão |
|---|---|
| `population` | 64 |
| `generations` | 300 |
| `elites` | 4 (passam intactos) |
| `tournament_k` | 3 |
| `crossover_rate` | 0.7 (cruzamento uniforme por gene) |
| `mutation_rate` | 0.1 (fração de genes mutados) |
| `sigma0` / `sigma_decay` / `sigma_min` | 0.05 / 0.995 / 0.005 (mutação gaussiana) |
| `immigrants` | 0.05 (fração de indivíduos aleatórios por geração) |
| `mazes_per_eval` | 24 (os **mesmos** labirintos para toda a população na geração; novos a cada geração) |
| `steps_factor` | 6 |
| `workers` | `cpu_count - 1` |

Fitness de um indivíduo (média sobre os labirintos da geração):

- Sucesso: `1.0 + efficiency_weight * (optimal_length / steps)` com `efficiency_weight: 0.5`.
- Falha: `progress_weight * (1 - best_dist / start_dist)` com `progress_weight: 0.5`, onde `best_dist` é a menor distância BFS atingida (informação privilegiada só no fitness, não na observação).
- Penalidade de norma L2 dos pesos pequena (`l2: 1e-4`).

Registrar por geração: fitness melhor/média/desvio/mediana, taxa de sucesso do melhor, sigma atual, diversidade (distância média entre pares amostrados), tempo da geração, número de avaliações, hall da fama (melhor de todos os tempos). Salvar o melhor indivíduo de cada geração na validação periódica.

---

## 10. Configuração

- `configs/default.yaml` contém tudo. Arquivos por algoritmo só sobrescrevem o necessário. A config **resolvida** é salva na pasta da run.
- Ordem de precedência: `default.yaml` < arquivo do algoritmo < `--config` extra < `--set chave.sub=valor`.
- Validação com dataclasses (`config/schema.py`): chave desconhecida ou tipo errado falha com mensagem clara em português.
- Exemplo do esqueleto do `default.yaml` (o agente completa todos os parâmetros das seções 6 a 9):

```yaml
run:
  seed: 0
  device: cpu
  tag: ""
maze:
  train_sizes: [11, 13, 15, 17, 21]
  train_braid: [0.0, 0.1, 0.3, 0.6]
  train_open_walls: [0.0, 0.1]
  algorithms: [dfs, prim]
  min_dist_frac: 0.6
  presets: {easy: {...}, medium: {...}, hard: {...}}
env:
  window_radius: 3
  steps_factor: 10
  min_steps: 100
  rewards: {goal: 1.0, step: -0.005, wall: -0.02, revisit: -0.01}
  shaping: {mode: bfs_potential, scale: 0.02}
model:
  preset: small
curriculum:
  enabled: true
  advance_threshold: 0.8
  stages: [[7, 9, 11], [11, 15], [15, 21]]
validation:
  suite: val_v1
  every: auto
tracking:
  checkpoints: 10          # quantidade distribuída ao longo do treino
  live_save_every_s: 10
viz:
  theme: neon
algo: {}                   # preenchido pelo arquivo de cada algoritmo
```

---

## 11. CLI

Execução: `python -m dedalo <comando>`. Todos os textos de ajuda em português.

| Comando | Função |
|---|---|
| `train --algo {bc,dagger,ppo,evolution} [--config ARQ] [--set k=v ...] [--tag NOME] [--seed N] [--watch] [--resume RUN] [--init-from RUN]` | Treina e cria `runs/NNN_algo_tag/`. `--watch` abre a janela ao vivo em processo separado. Sem `--watch`, treina sem janela. |
| `watch-train RUN` | Abre a janela ao vivo para uma run em andamento (ou reabre uma terminada, reproduzindo as métricas e os checkpoints). |
| `watch RUN [--size N] [--preset easy\|medium\|hard] [--seed N] [--speed X] [--theme T] [--record ARQ.gif]` | Mostra o agente treinado jogando em um labirinto novo. Teclas: espaço pausa, setas ajustam velocidade, `N` novo labirinto, `V` mostra/oculta a janela de visão, `T` troca o tema, `R` reinicia, `ESC` sai. |
| `eval RUN [--suite benchmark_v1] [--quick]` | Roda a avaliação completa (ou rápida) e grava em `eval/`. |
| `record RUN` | Gera os replays/GIFs padrão da run (seção 14.4). |
| `compare RUN RUN ... [--out DIR]` | Compara runs no mesmo benchmark (seção 15). |
| `report RUN` | Regenera `summary.md`, `summary_posts.json` e gráficos de uma run. |
| `posts RUN RUN ... [--out posts/NOME]` | Monta o pacote para os posts (seção 15.3). |
| `list` | Lista as runs (lê `runs/index.csv`). |
| `maze [--size N] [--preset P] [--seed N]` | Pré-visualiza um labirinto gerado, com métricas estruturais. |

Ao terminar o treino, `train` executa automaticamente: avaliação final no benchmark, `report` e `record`. Flag `--no-post` desliga essas etapas.

---

## 12. Registro do treinamento

Cada `train` cria `runs/NNN_<algo>[_<tag>]/` (NNN sequencial com 3 dígitos). Escolhi esse padrão em vez de `genN` para não confundir com "gerações" do algoritmo genético.

```
runs/003_ppo_shaping/
├── config.yaml               # configuração resolvida completa
├── manifest.json             # identidade e ambiente da run
├── log.txt                   # log legível (stdout espelhado)
├── metrics.jsonl             # TODAS as métricas de treino e validação (uma linha = um evento)
├── metrics.csv               # mesma coisa em formato tabular
├── models/
│   ├── final.pt
│   ├── best.pt               # melhor na validação
│   ├── ckpt_p000.pt ... ckpt_p100.pt   # checkpoints por % do treino (para a linha do tempo)
│   └── live.pt               # snapshot atualizado a cada poucos segundos (janela ao vivo)
├── eval/
│   ├── validation.jsonl      # validação periódica durante o treino
│   ├── final_episodes.csv    # um episódio por linha (benchmark completo)
│   ├── final_by_cell.csv     # agregado por tamanho x preset
│   └── final_summary.json
├── plots/                    # PNGs
├── replays/                  # GIFs/MP4
├── summary.md                # resumo legível
└── summary_posts.json        # resumo estruturado para enviar ao Claude
```

### 12.1 `manifest.json`

`run_id`, `algo`, `tag`, `status` (`running|completed|interrupted|failed`), `started_at`, `ended_at`, `duration_s`, `command` (linha de comando), `seed`, `git_commit` (ou null), `n_params`, `model_preset`, `env_steps_total`, `samples_total`, `expert_queries_total` (se houver), `hardware` (modelo da CPU, núcleos, RAM, SO), `versions` (python, torch, numpy, sb3, gymnasium, pygame), `config_hash`, `parent_run` (se `--init-from`/`--resume`).

### 12.2 `metrics.jsonl`

Uma linha JSON por evento: `{"t": segundos_desde_início, "step": int, "kind": "train|val|event", ...métricas}`. Chaves padronizadas por algoritmo (usar exatamente estes nomes):

- `bc`: `epoch, loss, action_acc, samples_seen`
- `dagger`: `iteration, beta, rollout_success, buffer_size, loss, action_acc, expert_queries`
- `ppo`: `timesteps, ep_rew_mean, ep_len_mean, train_success, entropy, approx_kl, clip_fraction, explained_variance, policy_loss, value_loss, fps`
- `evolution`: `generation, fitness_best, fitness_mean, fitness_median, fitness_std, best_success, sigma, diversity, gen_time_s, evaluations_total`
- `val` (todos): `val_success_overall`, `val_success_by_size` (dict), `val_spl`, `val_path_ratio`
- `event`: marcos como `curriculum_advance`, `new_best`, `checkpoint_saved`, `interrupted`.

### 12.3 `tracker` (`tracking/tracker.py`)

API única para os algoritmos: `log(kind, step, **metrics)`, `event(name, **data)`, `maybe_validate(policy, step)`, `save_checkpoint(policy, tag, meta)`, `save_live(policy)` (escrita atômica: arquivo temporário + rename), `finish(status)`. Cuida de metrics.jsonl/csv, log.txt, manifest e `runs/index.csv` (colunas: run_id, algo, tag, status, started_at, duration_s, final_success, n_params).

---

## 13. Avaliação e benchmark

### 13.1 Seeds disjuntas (`config/seeds.py`)

Treino usa seeds a partir de `0`; validação a partir de `10_000_000`; benchmark a partir de `20_000_000`. Nenhum labirinto de avaliação pode aparecer no treino (testar).

### 13.2 Suites (`configs/suites.yaml`)

- `val_v1` (rápida, usada durante o treino): tamanhos `[11, 21, 31]` x presets `[medium, hard]` x 20 episódios. O tamanho 31 nunca é treinado, então a curva de validação mostra generalização ao longo do treino.
- `benchmark_v1` (final): tamanhos `[7, 11, 15, 21, 31, 41, 61]` x presets `[easy, medium, hard]` x 100 episódios (`--quick`: 20). Labirintos totalmente determinísticos: seed = f(tamanho, preset, índice).
- O benchmark é **versionado**: nunca alterar `benchmark_v1`; mudanças criam `benchmark_v2` para manter comparabilidade entre runs antigas e novas.
- Opcional: `stress_v1` com tamanho 81 e 101, só preset `hard`.

### 13.3 Métricas por episódio (`evaluation/episode_metrics.py`)

`success`, `steps`, `optimal_length`, `path_ratio` (steps/optimal, só sucessos), `spl` (success * optimal / max(steps, optimal)), `timeout`, `revisit_ratio` (passos em células já visitadas / passos), `dead_end_entries`, `wall_bumps`, `loop_detected` (mesma célula visitada ≥ K vezes), `inference_ms_per_step`, além das métricas estruturais do labirinto (seção 6.5).

### 13.4 Agregação (`evaluation/aggregate.py`)

Por célula (tamanho x preset): `n`, `success_rate` com **intervalo de confiança de Wilson 95%**, `spl_mean`, `path_ratio_mean/median`, `timeout_rate`, `revisit_ratio_mean`. Além disso, agregados globais:

- `success_train_range` (tamanhos vistos no treino) e `success_unseen_larger` (maiores que o maior do treino) e `success_unseen_smaller`.
- `generalization_gap = success_train_range - success_unseen_larger`.
- `max_size_90` e `max_size_50`: maior tamanho com sucesso ≥ 90% / ≥ 50% por preset.

### 13.5 Análise de falhas (`evaluation/failure_analysis.py`)

Classificar cada falha: `loop` (ciclo detectado), `dead_end_trap` (esgotou passos dentro de ramo sem saída), `wandering` (outros timeouts). Guardar a distribuição por algoritmo e por tamanho. Isso vira conteúdo de post ("como cada método falha").

---

## 14. Visualização

Estética: simples e procedural. Nenhum asset externo; tudo desenhado em código.

### 14.1 Tema e textura (`viz/theme.py`, `viz/procedural.py`)

- Temas: `neon` (fundo escuro, trilha em gradiente ciano→magenta), `paper` (fundo claro, traço de tinta), `terminal` (verde sobre preto). Selecionáveis por `viz.theme` e tecla `T`.
- Procedural: variação sutil de cor por célula usando ruído de valor determinístico a partir de `(seed, x, y)`; paredes com leve bisel e tom variável; piso com granulação; a saída pulsa; o agente tem brilho (glow) simples; a trilha de visitadas desbota com a recência e muda de matiz ao longo do caminho; opcional overlay da janela de visão do agente (tecla `V`).
- Labirintos grandes (61+) escalam a célula para caber na janela; abaixo de 21 células o tamanho de célula é limitado para não ficar gigante.

### 14.2 Ver o treinamento ao vivo (`viz/live_view.py`)

Processo **separado** do treino. Lê `metrics.jsonl` (acompanhando o fim do arquivo) e `models/live.pt` (recarrega quando muda). Layout:

- Esquerda: labirinto de demonstração onde o agente joga com a política atual (reinicia em um labirinto novo quando termina; alterna entre um tamanho de treino e um tamanho nunca visto). O rollout de demonstração roda **dentro do processo da janela**, então não atrasa o treino.
- Direita: sparklines das métricas principais do algoritmo (definidas em um dicionário `PANEL_METRICS[algo]`), contador de passos/geração/iteração, tempo decorrido, taxa de sucesso atual na validação por tamanho.
- Extras por algoritmo: DAgger mostra beta e tamanho do buffer; PPO mostra fps e entropia; evolução mostra a distribuição de fitness da população (strip plot) e o sigma.
- Teclas: espaço pausa a demonstração, `T` tema, `ESC` fecha a janela **sem interromper o treino**.
- `train --watch` apenas lança `watch-train` como subprocesso. Treinar sem janela é o padrão.

### 14.3 Ver o agente treinado (`viz/player.py`, comando `watch`)

Mesmo renderizador, mas sobre um checkpoint (`best.pt` por padrão, `--model final|best|ckpt_p050`). Mostra no rodapé: passos, ótimo, razão do caminho, revisitas, tamanho, preset e métricas estruturais do labirinto.

### 14.4 Gravação (`viz/recorder.py`, `viz/timeline.py`, comando `record`)

Renderização offscreen (sem abrir janela; usar `SDL_VIDEODRIVER=dummy`) para numpy e depois GIF/MP4. Gerar automaticamente ao fim de cada run, em `replays/`:

1. `solve_easy_small.gif`, `solve_hard_train_size.gif`, `solve_unseen_large.gif` (maior tamanho do benchmark que a run resolve), `solve_largest_benchmark.gif`.
2. `failure_example.gif` (um episódio de falha típico, para mostrar loop/beco).
3. `timeline.gif` + `timeline.png`: **o mesmo labirinto** resolvido pelos checkpoints `ckpt_p000`, `p025`, `p050`, `p075`, `p100` lado a lado. Mostra o agente aprendendo.
4. Em `compare`: `side_by_side.gif` com N runs resolvendo o mesmo labirinto simultaneamente.

---

## 15. Relatórios e pacote para os posts

Os dados precisam permitir responder, sem ambiguidade:

1. Qual foi a arquitetura, quantos parâmetros e qual a observação? (igual para todos)
2. Quanto custou treinar cada método (tempo, passos de ambiente, amostras, consultas ao especialista, hardware)?
3. Como a curva de aprendizado evolui (sucesso x passos e sucesso x tempo)?
4. Qual a taxa de sucesso por tamanho e por dificuldade, com intervalo de confiança?
5. Até que tamanho cada método generaliza (`max_size_90`, `max_size_50`) e qual o `generalization_gap`?
6. Qual a eficiência dos caminhos (`path_ratio`, `spl`)?
7. Como cada método falha (loop, beco, vagueio)?
8. O que muda sem shaping (PPO), sem ruído (BC) ou com DAgger no lugar de BC (ablações)?

### 15.1 `summary.md` e `summary_posts.json` (por run)

`summary.md` em português: identidade da run, configuração relevante, custo, curva resumida, tabela por tamanho x preset, destaques e falhas, lista de mídias.

`summary_posts.json` (chaves em inglês, valores numéricos exatos, nada arredondado antes da hora):

```json
{
  "run_id": "...", "algo": "...", "tag": "...",
  "setup": {"model_preset": "small", "n_params": 0, "window": "7x7", "train_sizes": [], "seed": 0, "hardware": "..."},
  "cost": {"duration_s": 0, "env_steps": 0, "samples": 0, "expert_queries": 0},
  "hyperparameters": {},
  "learning_curve": [{"step": 0, "t": 0, "val_success": 0.0}],
  "benchmark": {"cells": [{"size": 0, "preset": "", "n": 0, "success": 0.0, "ci_low": 0.0, "ci_high": 0.0, "spl": 0.0, "path_ratio": 0.0}]},
  "generalization": {"success_train_range": 0.0, "success_unseen_larger": 0.0, "success_unseen_smaller": 0.0, "generalization_gap": 0.0, "max_size_90": {}, "max_size_50": {}},
  "failures": {"loop": 0.0, "dead_end_trap": 0.0, "wandering": 0.0},
  "media": ["replays/..."]
}
```

A curva de aprendizado vem reduzida a ~50 pontos.

### 15.2 `compare`

Entrada: 2 ou mais runs. Só compara runs avaliadas na **mesma versão do benchmark** (senão, erro claro). Saída em `posts/.../` ou `--out`: `comparison.md`, `comparison.json`, gráficos: sucesso x tamanho por algoritmo (com IC), heatmaps tamanho x preset lado a lado, curva de aprendizado x passos e x tempo, custo x resultado, distribuição de falhas, caminho médio relativo ao ótimo, `side_by_side.gif`.

### 15.3 `posts` (pacote para me enviar)

Gera `posts/<nome>/` contendo:

- `comparison.json` e `comparison.md`
- `facts.md`: lista de afirmações **verificáveis**, cada uma com o número, o intervalo de confiança quando existir e a origem (arquivo + caminho da chave). Exemplo: "PPO resolveu 94% (IC95% 91-96) dos labirintos 41x41 nunca vistos (treinou até 21x21). Fonte: `runs/003_ppo/eval/final_by_cell.csv`, linha size=41, preset=hard". Gerado só a partir dos dados, sem adjetivos.
- `configs/` com as `config.yaml` das runs
- `media/` com as mídias selecionadas
- `README.txt` dizendo quais arquivos enviar ao Claude: `comparison.json`, `facts.md`, os `summary_posts.json` e os `config.yaml`.

Regras do `facts.md` (`reporting/facts.py`): incluir, quando houver dados, maior tamanho com ≥ 90% por algoritmo; sucesso dentro e fora da faixa de treino; custo de treino por método; melhor método por preset **apenas se** os intervalos de confiança não se sobrepõem (senão registrar "diferença não conclusiva"); ablações detectadas pela diferença de config entre runs.

---

## 16. Testes (`tests/`)

Obrigatórios, rápidos (a suíte completa roda em < 2 min):

- Gerador: conexo, borda sólida, determinístico por seed, perfeito quando `braid=0`/`open_walls=0`, tamanho ímpar exigido.
- Solver: BFS correto em labirintos conhecidos; ação do especialista leva a distância menor em 1 de qualquer célula livre.
- Simetrias: especialista equivariante (transformar o labirinto transforma a ação de forma consistente).
- Ambiente: determinismo por seed; parede = fica parado; terminação e truncamento; `max_steps` correto.
- Observação: shapes idênticos em tamanhos 7 e 61; sem coordenadas absolutas.
- Seeds: nenhuma interseção entre faixas train/val/benchmark.
- Modelo: roundtrip de checkpoint; número de parâmetros por preset dentro da faixa esperada; export SB3 equivalente.
- Evolução: operadores preservam o shape do genoma; elitismo preserva o melhor.
- Config: override por `--set`, chave inválida gera erro claro.
- Tracking: criação de `runs/NNN_...` incrementa; `metrics.jsonl` válido linha a linha; `index.csv` atualizado.
- Agregação: intervalo de Wilson contra valores conhecidos.
- Smoke: cada algoritmo treina com `configs/smoke.yaml` (poucos segundos), gera pasta completa, avalia e carrega o checkpoint.

---

## 17. Etapas de implementação

Fazer na ordem. Cada etapa só termina com os testes dela passando. Não pular etapas, não misturar responsabilidades.

1. **Esqueleto:** estrutura de pastas, `pyproject.toml`, `requirements.txt`, `Makefile`, config (`schema`, `loader`, `seeds`), CLI com subcomandos vazios. *Aceite:* `python -m dedalo --help` e testes de config.
2. **Labirinto:** gerador, start/goal, solver, métricas, presets, simetrias. *Aceite:* testes da seção 16 para labirinto; comando `maze` imprime um labirinto em ASCII e suas métricas.
3. **Ambiente:** core, observação, recompensa, gym wrapper, batch runner. *Aceite:* testes de ambiente/observação; agente aleatório roda em lote.
4. **Modelo e checkpoint:** encoder, policy_net, presets, checkpoint. *Aceite:* roundtrip, contagem de parâmetros.
5. **Tracking:** run_dir, tracker, manifest, registry, system_info. *Aceite:* testes de tracking.
6. **Avaliação:** suites, evaluator, métricas, agregação, análise de falhas. *Aceite:* avaliar uma política aleatória e uma política "especialista" (BFS embrulhado como Policy, deve chegar a ~100%).
7. **BC e DAgger:** dataset, bc, dagger. *Aceite:* smoke de ambos; BC supera a política aleatória no val.
8. **Evolução:** genome, operadores, fitness, paralelo, laço. *Aceite:* smoke; fitness médio sobe em poucas gerações no smoke.
9. **PPO:** adapter, export, callbacks. *Aceite:* smoke; teste de equivalência do export.
10. **Visualização:** tema, procedural, renderer, player (`watch`), gravação, timeline. *Aceite:* `watch` abre e roda um episódio; `record` gera GIF sem abrir janela (modo headless).
11. **Janela ao vivo:** `live_view` e `watch-train`, `train --watch`. *Aceite:* abrir durante um smoke e acompanhar curvas e demonstração.
12. **Relatórios:** plots, summary, compare, facts, pacote `posts`. *Aceite:* gerar pacote a partir de 2 runs smoke; `facts.md` cita arquivo e chave de cada número.
13. **Documentação:** `README.md` com instalação, exemplos de cada comando, estrutura da pasta de run e como montar o pacote de posts.
14. **Ajuste de qualidade:** rodar `make train-all` com as configs padrão, conferir tempos (alvos em CPU de desktop: bc < 10 min, dagger < 25 min, ppo < 45 min, evolution < 40 min; se estourar, reduzir os padrões nos YAML e anotar no README) e corrigir o que aparecer.

---

## 18. Critérios de aceite do projeto

- `make test` e `make smoke` passam.
- Treinar qualquer algoritmo de novo é só `python -m dedalo train --algo X [--set ...]`, sem editar código, e cria uma pasta nova em `runs/`.
- `--watch` mostra o treino ao vivo; `watch RUN` mostra o agente treinado; `record` gera GIFs headless.
- Cada run tem todos os arquivos da seção 12 e `summary_posts.json` completo.
- `compare` e `posts` funcionam com 2 a 5 runs e recusam comparar benchmarks de versões diferentes.
- Nenhum arquivo passa de ~250 linhas; nenhum módulo de algoritmo importa `pygame`.
- O README não promete resultados; os relatórios só afirmam o que os números sustentam.

---

## 19. Regras de trabalho para o agente

1. Siga as etapas da seção 17 na ordem. Ao fim de cada etapa: rode os testes, corrija o que falhar e só então siga.
2. Não invente parâmetros fora da config. Se precisar de um novo, adicione ao `schema.py` e ao `default.yaml`.
3. Não altere `benchmark_v1` depois de criado.
4. Se algo na especificação estiver ambíguo ou inviável (ex.: tempo de treino muito acima do alvo), registre a decisão em `DECISIONS.md` com o motivo, em vez de mudar silenciosamente.
5. Prefira código simples e legível a otimizações prematuras; otimize só o `batch_runner` e a observação, que são o gargalo.
6. Nunca usar informação do BFS na observação do agente.
