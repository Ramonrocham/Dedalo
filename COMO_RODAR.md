# Como rodar o Dédalo — passo a passo

Guia prático para Windows/PowerShell. Todos os comandos abaixo devem ser
executados **na raiz do projeto**:

```powershell
cd C:\Users\aramo\OneDrive\Documentos\Dedalo
```

O ambiente virtual `.venv` já está criado e com as dependências instaladas. Se
você estiver em outra máquina ou o venv não existir, siga a seção
**Instalação** do `README.md` antes de continuar.

Em todos os exemplos usamos o caminho explícito do Python, então não é preciso
ativar o venv:

```powershell
.\.venv\Scripts\python.exe --version
```

> Os identificadores de run usados nos exemplos (`000_bc_full`, `001_dagger_full`
> etc.) são apenas exemplos. Use `list` para ver os IDs reais da sua máquina.

---

## 1. Conferir se está tudo funcionando

Roda a suíte de testes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Esperado: **68 testes passando**.

Teste rápido de treino, sem avaliação nem replays (leva poucos segundos por
algoritmo):

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo bc --config smoke.yaml --tag teste --no-post
```

Troque `bc` por `dagger`, `ppo` ou `evolution` para testar os outros.

---

## 2. Visão geral dos comandos

| Comando | O que faz |
|---|---|
| `train` | Treina um algoritmo, cria `runs/NNN_algo_tag/`, avalia, gera relatório e replays. |
| `watch-train` | Abre a janela ao vivo de uma run em andamento (ou de uma run já terminada, usando o checkpoint final). |
| `watch` | Mostra o agente treinado jogando em um labirinto novo. |
| `eval` | Roda o benchmark em uma run e grava os resultados em `eval/`. |
| `record` | Gera os GIFs e a timeline de uma run **sem abrir janela**. |
| `report` | Regenera `summary.md`, `summary_posts.json` e os gráficos. |
| `compare` | Compara duas ou mais runs avaliadas no mesmo benchmark. |
| `posts` | Monta o pacote de posts (comparação, fatos, configs, summaries e mídias). |
| `list` | Lista as runs registradas em `runs/index.csv`. |
| `maze` | Mostra um labirinto em ASCII com suas métricas estruturais. |

Ajuda de qualquer comando:

```powershell
.\.venv\Scripts\python.exe -m dedalo --help
.\.venv\Scripts\python.exe -m dedalo train --help
```

---

## 3. Treinar (`train`)

### 3.1. Exemplo básico

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo bc --tag meu_bc
```

Ao final ele imprime algo como:

```text
run 000_bc_meu_bc: bc
...
Run concluída: ...\runs\000_bc_meu_bc
```

O nome completo da run é o que você usa em `watch`, `eval`, `record`, `report`,
`compare` e `posts`.

### 3.2. Algoritmos disponíveis

| `--algo` | O que é | Tempo aproximado com os padrões |
|---|---|---|
| `bc` | Behavior Cloning: imita o especialista BFS. | ~9 min (estimado) |
| `dagger` | DAgger: imitação com correções do especialista. | ~14 min |
| `ppo` | Aprendizado por reforço com Stable-Baselines3 (máscara e entropia agendada). | ~17 min |
| `evolution` | Neuroevolução: GA ou ES sobre os pesos, com cobertura no fitness. | ~17 min |

Os tempos incluem avaliação final, relatório e replays. Para treinar sem essa
etapa final, use `--no-post`; para um teste muito rápido, use
`--config smoke.yaml`.

### 3.3. Flags do `train`

| Flag | O que faz | Exemplo |
|---|---|---|
| `--algo` | **Obrigatória.** Escolhe `bc`, `dagger`, `ppo` ou `evolution`. | `--algo ppo` |
| `--config` | Mescla um YAML extra sobre a config do algoritmo. | `--config smoke.yaml` |
| `--set CHAVE=VALOR` | Sobrescreve um valor da config. Pode repetir. | `--set algo.ppo.total_timesteps=200000` |
| `--tag` | Rótulo livre que entra no nome da run. | `--tag teste` |
| `--seed` | Seed do treino. | `--seed 42` |
| `--seeds` | Treina uma run por seed (não combine com `--seed`). | `--seeds 0 1 2` |
| `--watch` | Abre a janela ao vivo em um processo separado. | `--watch` |
| `--resume RUN` | Carrega os pesos da run indicada e continua o treino. | `--resume 000_bc_full` |
| `--init-from RUN` | Inicializa os pesos com os da run indicada (registra a run mãe). | `--init-from 000_bc_full` |
| `--no-post` | Não avalia, não gera relatório e não grava replays ao final. | `--no-post` |

Observação: `--resume` e `--init-from` carregam **apenas os pesos** do
checkpoint (`best`, `final` ou `live`); o estado do otimizador não é
persistido. A diferença é semântica: `--init-from` deixa explícito que é uma
inicialização; `--resume` indica continuidade. Veja `DECISIONS.md`.

### 3.4. Variações úteis

Treino com a configuração v2 (memória, máscara, avaliação dual e ajustes novos):

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --config v2.yaml --tag ppo_v2
```

Três seeds para medir variância (cada run recebe o sufixo `_s<seed>`):

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo bc --config v2.yaml --seeds 0 1 2 --tag bc_v2
```

Orçamento por tempo, útil para comparar algoritmos com o mesmo custo:

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --config v2.yaml --set train.time_budget_s=900 --tag ppo_15min
```

Ablações (memória, máscara, shaping e novidade):

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --config v2.yaml --config abl_no_memory.yaml --tag sem_memoria
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --config v2.yaml --config abl_no_mask.yaml --tag sem_mascara
```

Treino completo de PPO com outra seed:

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --seed 42 --tag ppo_seed42
```

PPO curto, só para testar a pipeline:

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --set algo.ppo.total_timesteps=200000 --tag ppo_curto
```

BC com menos épocas:

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo bc --set algo.bc.epochs=2 --tag bc_curto
```

Evolução com mais gerações (melhora o resultado, mas demora mais):

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo evolution --set algo.evolution.generations=200 --tag evolution_200
```

Smoke de todos os algoritmos, sem pós-processamento:

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo bc --config smoke.yaml --no-post
.\.venv\Scripts\python.exe -m dedalo train --algo dagger --config smoke.yaml --no-post
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --config smoke.yaml --no-post
.\.venv\Scripts\python.exe -m dedalo train --algo evolution --config smoke.yaml --no-post
```

Inicializar PPO com os pesos de uma run de BC:

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --init-from 000_bc_full --tag ppo_de_bc
```

---

## 4. Assistir ao treino ao vivo

### Opção A — o próprio `train` abre a janela

```powershell
.\.venv\Scripts\python.exe -m dedalo train --algo bc --watch
```

A janela mostra o agente jogando, as curvas e a validação por tamanho.
**ESC fecha somente a janela; o treino continua.** Quando o treino termina, a
janela é encerrada automaticamente.

### Opção B — dois terminais (recomendado)

**Terminal 1 — treino:**

```powershell
cd C:\Users\aramo\OneDrive\Documentos\Dedalo
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --tag meu_ppo
```

**Terminal 2 — janela ao vivo:**

```powershell
cd C:\Users\aramo\OneDrive\Documentos\Dedalo
.\.venv\Scripts\python.exe -m dedalo list
.\.venv\Scripts\python.exe -m dedalo watch-train 000_ppo_meu_ppo
```

O `watch-train` lê `metrics.jsonl` e `models/live.pt` a cada atualização. Se a
run já terminou, ele cai para `final.pt` ou `best.pt` e mostra as curvas
gravadas.

Teclas no `watch-train`:

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Pausa/retoma a demonstração. |
| `T` | Troca o tema visual. |
| `ESC` | Fecha a janela **sem interromper o treino**. |

> O `watch-train` sempre procura a run em `runs/` relativo ao diretório atual.
> Rode-o na raiz do projeto para encontrar a run criada pelo `train`.

---

## 5. Treinar os quatro algoritmos em sequência

No PowerShell, na raiz do projeto:

```powershell
$py = ".\.venv\Scripts\python.exe"
foreach ($algo in "bc", "dagger", "ppo", "evolution") {
    & $py -m dedalo train --algo $algo --tag full
    if ($LASTEXITCODE -ne 0) { break }
}
```

Isso cria runs como `000_bc_full`, `001_dagger_full`, etc. Se já existirem runs,
os números continuam (`004_...`, `005_...`); confira com `list`.

Se quiser assistir a um deles, abra outro terminal durante a execução e use
`watch-train` com o ID correspondente.

---

## 6. Ver o agente treinado jogando (`watch`)

```powershell
.\.venv\Scripts\python.exe -m dedalo watch 000_bc_full
```

Por padrão usa o maior tamanho de treino, preset `hard`, checkpoint `best` e
velocidade de 8 passos por segundo.

### Flags do `watch`

| Flag | O que faz | Exemplo |
|---|---|---|
| `--model` | Checkpoint: `best`, `final`, `live` ou `ckpt_p050`. | `--model final` |
| `--size` | Lado do labirinto (ímpar). | `--size 21` |
| `--preset` | Dificuldade: `easy`, `medium` ou `hard`. | `--preset hard` |
| `--seed` | Seed do labirinto. | `--seed 7` |
| `--speed` | Passos por segundo. | `--speed 12` |
| `--theme` | Tema visual: `neon`, `paper` ou `terminal`. | `--theme paper` |
| `--record` | Grava o primeiro episódio em GIF/MP4. | `--record replay.gif` |

Exemplos:

```powershell
# labirinto maior, mais devagar, tema claro
.\.venv\Scripts\python.exe -m dedalo watch 002_ppo_full --size 31 --preset hard --speed 4 --theme paper

# gravar um episódio
.\.venv\Scripts\python.exe -m dedalo watch 002_ppo_full --size 21 --record replay_ppo.gif

# usar o checkpoint final em vez do best
.\.venv\Scripts\python.exe -m dedalo watch 002_ppo_full --model final
```

Teclas no `watch`:

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Pausa/retoma. |
| `V` | Mostra/oculta a janela de visão do agente. |
| `T` | Troca o tema. |
| `R` | Reinicia o mesmo labirinto. |
| `N` | Gera um labirinto novo. |
| `→` / `←` | Aumenta/diminui a velocidade. |
| `ESC` | Sai. |

### `watch` x `watch-train`

- `watch-train RUN` → janela do **treino em andamento**, lendo métricas e o
  checkpoint `live.pt`.
- `watch RUN` → agente **já treinado** jogando em um labirinto novo, com
  controles de velocidade e gravação.

---

## 7. Avaliar uma run (`eval`)

```powershell
.\.venv\Scripts\python.exe -m dedalo eval 000_bc_full
```

Roda o benchmark completo (100 episódios por célula, 2100 no total) e grava em
`runs/000_bc_full/eval/`. A avaliação roda nos modos `deterministic` e
`sampled` (configuráveis em `evaluation.modes`) e grava também `eval/meta.json`
com a identidade da política.

| Flag | O que faz | Exemplo |
|---|---|---|
| `--quick` | 20 episódios por célula, bem mais rápido. | `--quick` |
| `--suite` | Escolhe outra suite (padrão: benchmark da config). | `--suite stress_v1` |

Exemplos:

```powershell
# avaliação rápida
.\.venv\Scripts\python.exe -m dedalo eval 000_bc_full --quick

# stress em labirintos 81x81 e 101x101
.\.venv\Scripts\python.exe -m dedalo eval 002_ppo_full --suite stress_v1
```

As suites ficam em `configs/suites.yaml`: `val_v1`, `benchmark_v1` e
`stress_v1`.

---

## 8. Gerar replays/GIFs (`record`)

```powershell
.\.venv\Scripts\python.exe -m dedalo record 000_bc_full
```

Gera em `runs/000_bc_full/replays/`:

- `solve_easy_small.gif`;
- `solve_hard_train_size.gif`;
- `solve_unseen_large.gif`;
- `solve_largest_benchmark.gif`;
- `failure_example.gif` (quando o agente falha em algum labirinto);
- `timeline.gif` e `timeline.png` (quando há pelo menos dois checkpoints).

Tudo sem abrir janela (usa `SDL_VIDEODRIVER=dummy`).

```powershell
# versão menor, útil para smoke
.\.venv\Scripts\python.exe -m dedalo record 000_bc_full --quick
```

> Replays marcados como `falha/timeout` são episódios em que o agente realmente
> não resolveu o labirinto; não é erro de gravação.

---

## 9. Regerar relatórios (`report`)

```powershell
.\.venv\Scripts\python.exe -m dedalo report 000_bc_full
```

Regenera `summary.md`, `summary_posts.json` e a pasta `plots/`. Use depois de
`eval` para que o benchmark apareça no resumo.

---

## 10. Comparar runs (`compare`)

```powershell
.\.venv\Scripts\python.exe -m dedalo compare 000_bc_full 001_dagger_full 002_ppo_full 003_evolution_full --out posts/comparison
```

Gera:

- `comparison.md` e `comparison.json`;
- `plots/` com curvas, heatmaps, custo × sucesso, razão de caminho e falhas;
- `side_by_side.gif` e `side_by_side.png` com as políticas resolvendo o mesmo
  labirinto.

| Flag | O que faz | Exemplo |
|---|---|---|
| `runs` | Duas ou mais runs avaliadas. | `000_bc_full 001_dagger_full` |
| `--out` | Diretório de saída (padrão: `posts/comparison`). | `--out posts/comparison` |

As runs precisam ter sido avaliadas na **mesma versão do benchmark**; caso
contrário o comando recusa a comparação. Quando as runs vierem de `--seeds`,
o `comparison.md` agrega média, desvio e IC95% por grupo e marca diferenças como
`inconclusivo` quando os intervalos se sobrepõem ou há menos de duas seeds.

---

## 11. Montar o pacote de posts (`posts`)

```powershell
.\.venv\Scripts\python.exe -m dedalo posts 000_bc_full 001_dagger_full 002_ppo_full 003_evolution_full --out posts/pacote
```

Cria em `posts/pacote/`:

- `comparison.md` e `comparison.json`;
- `facts.md` com cada afirmação e a origem exata (arquivo + chave);
- `configs/*.yaml`;
- `summaries/*.json`;
- `media/` com os replays das runs e o `side_by_side.gif`;
- `plots/`;
- `README.txt` dizendo o que enviar para análise.

| Flag | O que faz | Exemplo |
|---|---|---|
| `runs` | Duas ou mais runs avaliadas. | `000_bc_full 001_dagger_full` |
| `--out` | Diretório de saída (padrão: `posts/pacote`). | `--out posts/pacote` |

O `posts` já monta a comparação e o `side_by_side.gif`; o `compare` separado é
útil quando você quer só a comparação, sem o pacote completo.

---

## 12. Comandos auxiliares

### Listar runs

```powershell
.\.venv\Scripts\python.exe -m dedalo list
```

Lê `runs/index.csv` e mostra ID, status, sucesso final e número de parâmetros.

### Ver um labirinto

```powershell
.\.venv\Scripts\python.exe -m dedalo maze --size 21 --preset hard --seed 7
```

Imprime o labirinto em ASCII e métricas estruturais (becos, ciclos, armadilha,
etc.). Flags: `--size`, `--preset` e `--seed`.

---

## 13. Onde ficam os arquivos

Cada run fica em `runs/NNN_algo_tag/`:

```text
runs/000_bc_full/
  config.yaml            # config resolvida
  manifest.json          # status, tempo, hardware, versões
  metrics.jsonl          # curvas de treino e validação
  summary.md             # resumo legível
  summary_posts.json     # números para os posts
  models/
    best.pt              # melhor na validação
    final.pt             # ao final do treino
    live.pt              # atualizado durante o treino
    ckpt_p010.pt ...     # checkpoints percentuais
  eval/
    validation.jsonl
    final_summary.json
    final_by_cell.csv
    final_episodes.csv
    meta.json            # identidade da política avaliada
  plots/
  replays/
```

Comparações e pacotes ficam em `posts/`.

`runs/`, `posts/`, `.venv/` e caches estão no `.gitignore`; nada disso vai para
o Git.

---

## 14. Tempos de referência

Medidos em CPU de 16 threads, incluindo avaliação, relatório e replays:

| Algoritmo | Configuração padrão | Tempo aproximado |
|---|---|---|
| `bc` | 5000 labirintos, até 20 épocas com early stopping | ~9 min (estimado) |
| `dagger` | 800 labirintos iniciais, 15 iterações | ~14 min |
| `ppo` | 1.000.000 passos, entropia agendada | ~17 min |
| `evolution` | população 64, 100 gerações (GA ou ES) | ~17 min |

Esses tempos são da configuração v1; a v2 (memória e máscara) custa mais por
passo. Para comparar com orçamento igual, use `train.time_budget_s` e registre
o `stop_reason` no manifest. A evolução é o método mais fraco nesse orçamento
de 100 gerações (5,7% de sucesso no benchmark completo); aumentar
`algo.evolution.generations` ou ligar `relative_sigma`/`halving` no
`v2.yaml` são os caminhos para melhorar.

---

## 15. Dicas e problemas comuns

### “Run não encontrada”

Rode os comandos **na raiz do projeto** e confira o ID com:

```powershell
.\.venv\Scripts\python.exe -m dedalo list
```

### `--config smoke.yaml` não funciona

Com o terminal na raiz, use `--config smoke.yaml` (o loader procura também em
`configs/`). Caminhos relativos como `configs/smoke.yaml` também funcionam se o
diretório atual for a raiz.

### PowerShell bloqueia a ativação do venv

Não precisa ativar. Use sempre `.\.venv\Scripts\python.exe`. Se quiser ativar:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

### A janela não abre

`watch` e `watch-train` precisam de display. Em ambiente remoto/sem tela, use
`record` para gerar os GIFs sem janela.

### Vou deixar o notebook treinando

- Deixe na tomada.
- Tela pode apagar; o que suspende o treino é o **sleep** ou a tampa.
- Ajuste para não suspender:

```powershell
powercfg /change monitor-timeout-ac 5
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

- Configure a tampa para “Não fazer nada” quando estiver na tomada.
- **Pause o OneDrive** durante o treino (o projeto está dentro de
  `OneDrive\Documentos`).

Para reverter:

```powershell
powercfg /change monitor-timeout-ac 10
powercfg /change standby-timeout-ac 30
powercfg /change hibernate-timeout-ac 60
```

### Quero só ver funcionando rápido

```powershell
# treino de poucos segundos
.\.venv\Scripts\python.exe -m dedalo train --algo bc --config smoke.yaml --tag demo --no-post

# ver o agente jogando
.\.venv\Scripts\python.exe -m dedalo watch 000_bc_demo --size 11 --preset easy
```

---

## 16. Resumo dos comandos principais

```powershell
# testes
.\.venv\Scripts\python.exe -m pytest -q

# treino padrão (com avaliação, relatório e replays)
.\.venv\Scripts\python.exe -m dedalo train --algo bc --tag meu_bc

# treino v2 com três seeds e orçamento de 15 minutos por run
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --config v2.yaml --seeds 0 1 2 --set train.time_budget_s=900 --tag ppo_v2

# treino com janela ao vivo
.\.venv\Scripts\python.exe -m dedalo train --algo ppo --watch

# janela ao vivo em outro terminal
.\.venv\Scripts\python.exe -m dedalo list
.\.venv\Scripts\python.exe -m dedalo watch-train 000_ppo_meu_ppo

# ver o agente treinado
.\.venv\Scripts\python.exe -m dedalo watch 000_bc_meu_bc --size 21 --preset hard

# avaliar, gravar replays e regerar relatório
.\.venv\Scripts\python.exe -m dedalo eval 000_bc_meu_bc
.\.venv\Scripts\python.exe -m dedalo record 000_bc_meu_bc
.\.venv\Scripts\python.exe -m dedalo report 000_bc_meu_bc

# comparar e montar o pacote de posts
.\.venv\Scripts\python.exe -m dedalo compare 000_bc_meu_bc 001_ppo_meu_ppo --out posts/comparison
.\.venv\Scripts\python.exe -m dedalo posts   000_bc_meu_bc 001_ppo_meu_ppo --out posts/pacote
```
