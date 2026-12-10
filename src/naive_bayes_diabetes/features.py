"""Atributos de entrada e subconjuntos usados no projeto.

O GaussianNB trabalha diretamente com as duas variáveis numéricas; não há
padronização nem one-hot. A simplicidade é proposital: o desafio é comparar o
algoritmo e a qualidade da avaliação, não esconder o modelo atrás de um
pré-processamento grande.
"""

from __future__ import annotations

import pandas as pd

from .dados import ALVO, FEATURES


def matriz(base: pd.DataFrame, colunas: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """X e y, opcionalmente restritos a um subconjunto de features."""
    escolhidas = FEATURES if colunas is None else list(colunas)
    ausentes = [coluna for coluna in escolhidas if coluna not in base.columns]
    if ausentes:
        raise ValueError(f"Features ausentes: {', '.join(ausentes)}")
    return base[escolhidas], base[ALVO]


def subconjuntos() -> dict[str, list[str]]:
    """Ablação usada para medir quanto cada variável acrescenta."""
    return {
        "glicemia": ["glicemia"],
        "pressão arterial": ["pressao_arterial"],
        "glicemia + pressão": FEATURES.copy(),
    }
