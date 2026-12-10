"""Perfil da base: balanceamento, distribuições, correlações e repetições."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dados import ALVO, FEATURES, pares_de_medicao


def balanceamento(base: pd.DataFrame) -> pd.DataFrame:
    """Contagem e proporção de cada classe."""
    contagem = base[ALVO].value_counts().sort_index()
    total = len(base)
    return pd.DataFrame(
        {
            "classe": contagem.index,
            "pacientes": contagem.to_numpy(),
            "proporcao": (contagem / total).to_numpy(),
        }
    ).reset_index(drop=True)


def descritivas_por_classe(base: pd.DataFrame) -> pd.DataFrame:
    """Média, desvio, mínimo e máximo de cada variável em cada classe."""
    linhas = []
    for feature in FEATURES:
        sem = base.loc[base[ALVO] == 0, feature]
        com = base.loc[base[ALVO] == 1, feature]
        linhas.append(
            {
                "variavel": feature,
                "media_sem": sem.mean(),
                "media_com": com.mean(),
                "desvio_sem": sem.std(),
                "desvio_com": com.std(),
                "minimo": base[feature].min(),
                "maximo": base[feature].max(),
                "diferenca_relativa": (com.mean() - sem.mean()) / sem.mean(),
            }
        )
    return pd.DataFrame(linhas).set_index("variavel")


def correlacoes(base: pd.DataFrame) -> pd.Series:
    """Correlação de Pearson de cada variável com o alvo."""
    return (
        base[FEATURES + [ALVO]]
        .corr()[ALVO]
        .drop(ALVO)
        .sort_values(key=lambda serie: serie.abs(), ascending=False)
    )


def taxa_por_faixa(base: pd.DataFrame, coluna: str, largura: float = 5.0) -> pd.DataFrame:
    """Taxa de diabetes por faixa da variável, com o ponto médio de cada faixa."""
    minimo = float(base[coluna].min())
    maximo = float(base[coluna].max())
    cortes = np.arange(minimo, maximo + largura, largura)
    if cortes[-1] <= maximo:
        cortes = np.append(cortes, cortes[-1] + largura)
    faixas = pd.cut(base[coluna], bins=cortes, include_lowest=True, right=False)
    tabela = (
        base.groupby(faixas, observed=True)[ALVO]
        .agg(pacientes="count", casos="sum", taxa="mean")
        .reset_index(names="faixa")
    )
    tabela["centro"] = tabela["faixa"].apply(lambda intervalo: float(intervalo.mid))
    return tabela


def pares_frequentes(base: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """Medições mais repetidas, com a fração de casos positivos."""
    return pares_de_medicao(base).head(n).reset_index(drop=True)
