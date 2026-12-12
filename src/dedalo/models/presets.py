"""Presets de tamanho da rede (valores iniciais, ajustáveis na config)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    c1: int
    c2: int
    hidden: int


PRESETS = {
    "tiny": ModelPreset(8, 8, 32),
    "small": ModelPreset(16, 16, 64),
    "medium": ModelPreset(32, 32, 128),
}


def get_preset(name: str) -> ModelPreset:
    if name not in PRESETS:
        raise ValueError(f"Preset de modelo desconhecido: {name!r}. "
                         f"Use um de {sorted(PRESETS)}.")
    return PRESETS[name]
