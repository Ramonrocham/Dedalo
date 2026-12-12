# Decisões de implementação

Registro de decisões tomadas onde a especificação era ambígua ou inviável,
conforme a seção 19.4 do `PROJETO.md`.

## 1. Amostragem de treino vs. presets

A seção 6.7 fala em sortear "size, preset e algoritmo", mas `default.yaml`
define `maze.train_braid` e `maze.train_open_walls`. Decisão: o treino sorteia
`size` da faixa de treino (ou do estágio atual do currículo), `braid` e
`open_walls` das listas `train_*`, e o algoritmo da lista `maze.algorithms`.
Os presets (`easy`/`medium`/`hard`) são usados para avaliação e visualização,
onde a dificuldade precisa ter rótulo fixo e reprodutível.

## 2. SubprocVecEnv no PPO

A especificação pede `SubprocVecEnv` para `ppo.n_envs`. Em Linux, que é o alvo
do projeto, ele é usado normalmente. No Windows o `spawn` do SB3 reimporta o
processo principal e quebra chamadas feitas de dentro do pytest/CLI sem guarda
de `__main__`; nesse sistema o PPO cai para `DummyVecEnv`. A config e as
métricas continuam idênticas, só muda o paralelismo do ambiente.

## 3. Construção da config separada da schema

`config/schema.py` guarda apenas as dataclasses e constantes; a construção
estrita a partir de YAML e as checagens semânticas ficam em
`config/validation.py`. Foi uma divisão puramente mecânica para manter cada
arquivo abaixo de ~250 linhas, sem mudar mensagens de erro nem a API usada
pelo loader, pelas suites e pelos testes.

## 4. Padrões calibrados para o alvo de tempo em CPU

Os alvos da seção 17 (bc < 10 min, dagger < 25 min, ppo < 45 min, evolution <
40 min) foram medidos em um CPU de 16 threads, incluindo avaliação final,
relatório e replays. Medições com os padrões atuais: BC com 6000 labirintos/8
épocas levou 13,2 min (acima do alvo), DAgger 14,1 min, PPO com 1M passos
16,6 min e evolução com 100 gerações 16,5 min. Decisão: reduzir o BC para 5000
labirintos/8 épocas e otimizar a renderização (cache das células e trilha
amostrada), mirando ~9 min; manter o PPO em 1M passos e a evolução em 100
gerações, que ficam com folga confortável nos alvos mesmo em máquinas mais
lentas. A evolução é o método mais fraco nesse orçamento (5,7% de sucesso no
benchmark completo, contra 65% do BC e ~93% de DAgger/PPO); `generations` pode
ser aumentado via YAML ou `--set` quando houver tempo — as 300 gerações do
esqueleto original custariam cerca de 33 min só de treino. Esses números ficam
nos YAML e são citados no README; nada foi escondido no código.

## 5. `--resume` e `--init-from`

Os dois carregam os pesos de um checkpoint da run indicada. O formato de
checkpoint guarda a política e o preset da rede, mas não o estado do otimizador
nem o contador de passos do SB3. Assim, `--resume` continua o treino a partir
dos pesos (com um novo cronograma), enquanto `--init-from` faz o mesmo
explicitamente como inicialização. Uma retomada bit a bit do PPO exigiria
persistir o estado interno do SB3; isso ficou registrado como limitação.

## 6. `watch-train` em run terminada

`live.pt` é a fonte preferida durante o treino. Se ele não existir (run antiga
ou já finalizada), a janela cai para `final.pt` e depois `best.pt`, permitindo
reabrir uma run concluída e ver as curvas gravadas em `metrics.jsonl`. A
demonstração reinicia quando o checkpoint muda.

## 7. Gravação headless

`record` usa `SDL_VIDEODRIVER=dummy` antes de importar pygame e nunca abre
janela. Os frames são arrays numpy passados ao imageio, então a mesma
renderização serve para GIF, PNG da timeline e o `side_by_side.gif` do
`compare`.
