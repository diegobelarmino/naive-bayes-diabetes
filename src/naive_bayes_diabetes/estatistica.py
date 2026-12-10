"""Incerteza das métricas: bootstrap agrupado e estabilidade entre partições.

A base tem 995 linhas, mas só 150 medições independentes. O bootstrap precisa
reamostrar a medição inteira, não a linha solta; caso contrário, a dependência
entre linhas repetidas faz o intervalo de confiança parecer mais estreito do que
é.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .avaliacao import metricas
from .dados import chave_de_grupo

METRICAS_PADRAO = (
    "roc_auc",
    "acuracia",
    "sensibilidade",
    "especificidade",
    "precisao",
    "brier",
)


def _indices_por_grupo(base: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    grupos = chave_de_grupo(base).to_numpy()
    unicos = np.unique(grupos)
    indices = {grupo: np.flatnonzero(grupos == grupo) for grupo in unicos}
    return unicos, indices


def _reamostrar(
    gerador: np.random.Generator,
    unicos: np.ndarray,
    indices: dict[str, np.ndarray],
) -> np.ndarray:
    escolhidos = gerador.choice(unicos, size=len(unicos), replace=True)
    return np.concatenate([indices[grupo] for grupo in escolhidos])


def bootstrap_intervalos(
    base: pd.DataFrame,
    probabilidade: Sequence[float],
    limiar: float = 0.5,
    n_boot: int = 1_000,
    confianca: float = 0.95,
    semente: int = 42,
) -> pd.DataFrame:
    """Intervalo de confiança percentil para as métricas no limiar dado.

    Reamostra medições inteiras com reposição. Devolve uma linha por métrica,
    com valor pontual, limite inferior e limite superior.
    """
    if n_boot < 50:
        raise ValueError("Use pelo menos 50 reamostragens.")
    if not 0 < confianca < 1:
        raise ValueError("A confiança precisa estar entre 0 e 1.")

    y = base["diabetes"].to_numpy()
    prob = np.asarray(probabilidade, dtype=float)
    unicos, indices = _indices_por_grupo(base)
    gerador = np.random.default_rng(semente)
    alfa = (1 - confianca) / 2

    amostras: dict[str, list[float]] = {metrica: [] for metrica in METRICAS_PADRAO}
    for _ in range(n_boot):
        idx = _reamostrar(gerador, unicos, indices)
        avaliacao = metricas(y[idx], prob[idx], limiar)
        for metrica in METRICAS_PADRAO:
            amostras[metrica].append(avaliacao[metrica])

    pontual = metricas(y, prob, limiar)
    linhas = []
    for metrica, valores in amostras.items():
        inferior, superior = np.percentile(valores, [alfa * 100, (1 - alfa) * 100])
        linhas.append(
            {
                "metrica": metrica,
                "valor": pontual[metrica],
                "inferior": float(inferior),
                "superior": float(superior),
            }
        )
    return pd.DataFrame(linhas).set_index("metrica")


def bootstrap_diferenca(
    base: pd.DataFrame,
    probabilidade_a: Sequence[float],
    probabilidade_b: Sequence[float],
    metrica: str = "acuracia",
    limiar: float = 0.5,
    n_boot: int = 1_000,
    semente: int = 42,
) -> dict[str, float]:
    """Diferença entre dois modelos, com o mesmo bootstrap agrupado.

    Como as duas probabilidades vêm das mesmas dobras, a reamostragem é pareada:
    cada réplica usa os mesmos grupos nos dois modelos.
    """
    if metrica not in METRICAS_PADRAO:
        raise ValueError(f"Métrica desconhecida: {metrica}")
    if n_boot < 50:
        raise ValueError("Use pelo menos 50 reamostragens.")

    y = base["diabetes"].to_numpy()
    prob_a = np.asarray(probabilidade_a, dtype=float)
    prob_b = np.asarray(probabilidade_b, dtype=float)
    unicos, indices = _indices_por_grupo(base)
    gerador = np.random.default_rng(semente)

    diferencas = []
    for _ in range(n_boot):
        idx = _reamostrar(gerador, unicos, indices)
        valor_a = metricas(y[idx], prob_a[idx], limiar)[metrica]
        valor_b = metricas(y[idx], prob_b[idx], limiar)[metrica]
        diferencas.append(valor_a - valor_b)

    diferencas_array = np.asarray(diferencas)
    inferior, superior = np.percentile(diferencas_array, [2.5, 97.5])
    p_menor = (np.count_nonzero(diferencas_array <= 0) + 1) / (n_boot + 1)
    p_maior = (np.count_nonzero(diferencas_array >= 0) + 1) / (n_boot + 1)
    p_valor = min(1.0, 2 * min(p_menor, p_maior))

    pontual = metricas(y, prob_a, limiar)[metrica] - metricas(y, prob_b, limiar)[metrica]
    return {
        "metrica": metrica,
        "diferenca": float(pontual),
        "inferior": float(inferior),
        "superior": float(superior),
        "p_valor": float(p_valor),
    }
