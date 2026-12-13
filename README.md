# Dédalo: três jeitos de ensinar o mesmo agente a resolver labirintos

Uma comparação entre **imitação** (Behavior Cloning e DAgger), **reforço**
(PPO) e **evolução** (neuroevolução) usando a mesma rede neural, a mesma
observação local e o mesmo benchmark procedural.

O projeto mede e registra; não promete que uma família vence. Qualquer
afirmação em relatório ou pacote de posts precisa apontar para números
gravados em uma run.

A especificação completa está em `PROJETO.md`. O passo a passo de execução,
com todos os comandos e variações, está em `COMO_RODAR.md`.

## Instalação

Requer Python 3.10+. O alvo é CPU; não há dependência de CUDA.

Linux/macOS:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
```

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Também é possível usar `make setup` em ambiente Unix.

## Comandos

Todos os textos de ajuda estão em português:

```bash
python -m dedalo --help
```

| Comando | Exemplo | O que faz |
|---|---|---|
| `train` | `python -m dedalo train --algo ppo --config v2.yaml --tag shaping` | Treina, avalia no benchmark e gera relatório/replays. Use `--no-post` para parar após o treino. |
| `train --seeds` | `python -m dedalo train --algo bc --seeds 0 1 2` | Cria uma run por seed para medir variância e intervalos de confiança. |
| `train --watch` | `python -m dedalo train --algo bc --watch` | Abre a janela ao vivo em outro processo. |
| `watch-train` | `python -m dedalo watch-train 003_ppo_shaping` | Reabre a janela ao vivo de uma run. |
| `watch` | `python -m dedalo watch 003_ppo --size 21 --preset hard` | Mostra o agente jogando. Teclas: espaço pausa, setas mudam a velocidade, `N` novo labirinto, `V` janela de visão, `T` tema, `R` reinicia, `ESC` sai. |
| `eval` | `python -m dedalo eval 003_ppo --quick` | Roda o benchmark e grava em `eval/`. |
| `record` | `python -m dedalo record 003_ppo` | Gera GIFs e a linha do tempo em `replays/` sem abrir janela. |
| `report` | `python -m dedalo report 003_ppo` | Regenera `summary.md`, `summary_posts.json` e gráficos. |
| `compare` | `python -m dedalo compare 001_bc 002_dagger --out posts/cmp` | Compara runs na mesma versão do benchmark. |
| `posts` | `python -m dedalo posts 001_bc 002_ppo --out posts/pacote` | Monta o pacote com comparação, fatos, configs e mídias. |
| `list` | `python -m dedalo list` | Lista `runs/index.csv`. |
| `maze` | `python -m dedalo maze --size 21 --preset hard` | Imprime um labirinto em ASCII com métricas estruturais. |

## Configuração

Nenhum hiperparâmetro fica no código. A precedência é:

```text
configs/default.yaml
  < configs/<algoritmo>.yaml
  < --config ARQUIVO
  < --set chave.sub=valor
```

Exemplos:

```bash
python -m dedalo train --algo ppo --config v2.yaml --set algo.ppo.total_timesteps=500000
python -m dedalo train --algo bc --set env.shaping.mode=none --tag sem_shaping
python -m dedalo train --algo evolution --set algo.evolution.population=32
python -m dedalo train --algo ppo --seeds 0 1 2 --set train.time_budget_s=900
```

`configs/v2.yaml` liga a observação com memória (`obs.version: 2`), a máscara
de ações, a avaliação nos modos determinístico e amostrado e os ajustes novos
de BC/DAgger/PPO/evolução. As ablações ficam em `configs/abl_no_memory.yaml`,
`abl_no_mask.yaml`, `abl_no_shaping.yaml` e `abl_no_novelty.yaml`.

A config resolvida é copiada para a pasta da run. Os tamanhos de treino vêm de
`maze.train_sizes`; os presets `easy`/`medium`/`hard` são usados na avaliação e
na visualização. `train.time_budget_s` interrompe o treino pelo tempo e registra
`stop_reason: time_budget` no manifest.

`--resume RUN` e `--init-from RUN` carregam os pesos do checkpoint indicado
(`best`, `final` ou `live`) em uma run nova. O estado do otimizador não é
persistido; os detalhes estão em `DECISIONS.md`. Ao final do treino (sem
`--no-post`), a run é avaliada no benchmark, os replays são gravados e o
relatório é gerado.

## Estrutura de uma run

```text
runs/003_ppo_shaping/
├── config.yaml
├── manifest.json          # hardware, versões, commit, custo, status
├── log.txt
├── metrics.jsonl          # um evento JSON por linha
├── metrics.csv
├── models/
│   ├── final.pt
│   ├── best.pt
│   ├── live.pt
│   └── ckpt_p000.pt ... ckpt_p100.pt
├── eval/
│   ├── validation.jsonl
│   ├── final_episodes.csv
│   ├── final_by_cell.csv
│   ├── final_summary.json
│   └── meta.json          # identidade da política avaliada
├── plots/
├── replays/
├── summary.md
└── summary_posts.json
```

O checkpoint é autocontido: carregar `models/final.pt` não exige a config
original. A observação é sempre local (janela 7x7 + vetor de direção/distância
e última ação), sem coordenadas absolutas nem informação de BFS. Na versão v2,
entra também a memória comprimida de células vistas/visitas, sempre derivada do
que o agente já observou.

## Testes e smoke

```bash
make test
make smoke
```

`make smoke` treina os quatro algoritmos com `configs/smoke.yaml` e
`--no-post`, em poucos segundos cada. `make train-all` usa as configs padrão e
executa avaliação, relatório e gravação ao final de cada run.

### Tempos em CPU

Os padrões foram calibrados para um CPU de desktop de 16 threads e para os
alvos da seção 17 (bc < 10 min, dagger < 25 min, ppo < 45 min, evolution <
40 min), incluindo avaliação final, relatório e replays:

| algoritmo | treino padrão | tempo aproximado |
|---|---|---|
| bc | 5000 labirintos, até 20 épocas com early stopping | ~9 min (estimado) |
| dagger | 800 labirintos iniciais, 15 iterações | ~14 min |
| ppo | 1.000.000 passos, entropia agendada | ~17 min |
| evolution | população 64, 100 gerações (GA ou ES) | ~17 min |

Os tempos acima foram medidos na configuração v1; a v2 (memória e máscara)
adiciona custo por passo. Use `train.time_budget_s` para comparar orçamentos
iguais em vez de depender desses valores.

Os tempos incluem avaliação final, relatório e replays. O BC foi medido com
6000 labirintos (13 min); com 5000 e o renderizador com cache, a estimativa é
~9 min. A evolução com 100 gerações fica bem abaixo do alvo de 40 min, mas é o
método mais fraco no benchmark (5,7% de sucesso); aumentar
`algo.evolution.generations` no YAML ou via `--set` melhora o resultado — as 300
gerações do esqueleto original custariam ~33 min só de treino.

Os padrões também ficaram abaixo do esqueleto original do projeto: BC usa 5000
labirintos/8 épocas (em vez de 8000/10) e PPO usa 1M passos (em vez de 2M). Em
uma máquina mais lenta, reduza `algo.*` via `--set` ou use
`configs/smoke.yaml`. Os tempos crescem aproximadamente linearmente com essas
grandezas; a coleta do BC e o custo por geração da evolução dominam o total.

## Pacote de posts

```bash
python -m dedalo posts 001_bc 002_dagger 003_ppo 004_evolution
```

O pacote em `posts/pacote/` contém:

- `comparison.json` e `comparison.md`;
- `facts.md`, com cada afirmação e a origem exata (arquivo + chave);
- `configs/*.yaml`;
- `summaries/*.json` (os `summary_posts.json` das runs);
- `media/` com os replays;
- `README.txt` dizendo o que enviar para análise.

`facts.md` só marca um método como melhor em um preset quando os intervalos de
confiança não se sobrepõem; caso contrário, registra que a diferença não é
conclusiva.

## Estrutura do código

- `maze/`: geração, BFS, métricas, simetrias, presets e currículo.
- `env/`: dinâmica numpy, observação, recompensa, wrapper gym e batch runner.
- `models/`: encoder, `PolicyNet`, presets e checkpoint.
- `algorithms/`: imitação, PPO e evolução.
- `tracking/`: pasta da run, tracker, manifest e índice.
- `evaluation/`: suites, avaliação, agregação e análise de falhas.
- `viz/`: temas, renderer, player, gravação, timeline e janela ao vivo.
- `reporting/`: gráficos, resumos, comparação, fatos e pacote de posts.
