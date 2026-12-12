# Dédalo: três jeitos de ensinar o mesmo agente a resolver labirintos

Uma comparação justa entre **imitação** (BC, DAgger), **reforço** (PPO) e
**evolução** (neuroevolução) usando a mesma rede neural, a mesma observação
local e o mesmo benchmark procedural.

> Documentação completa em construção (etapa 13). A especificação do projeto
> está em `PROJETO.md`.

## Instalação

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
# CPU: instale o torch pelo índice oficial
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Uso

```bash
python -m dedalo --help
python -m dedalo train --algo bc
```

## Testes

```bash
make test
```
