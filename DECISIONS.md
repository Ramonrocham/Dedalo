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
