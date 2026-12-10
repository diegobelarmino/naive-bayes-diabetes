"""Modelo Gaussian Naive Bayes e validação honesta para uma base com repetições.

A base tem 995 linhas, mas só 150 medições distintas de (glicemia, pressão).
Um split aleatório comum coloca a mesma medição em treino e teste, e o modelo
parece melhor do que é. A validação padrão aqui é `StratifiedGroupKFold`, com o
grupo sendo a própria medição.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB

from .avaliacao import metricas
from .dados import FEATURES, chave_de_grupo
from .features import matriz, subconjuntos

SEMENTE = 42
N_FOLDS = 5


def criar_modelo() -> GaussianNB:
    """GaussianNB puro: as duas variáveis são contínuas e aproximadamente normais."""
    return GaussianNB()


def probabilidades_oof(
    base: pd.DataFrame,
    colunas: list[str] | None = None,
    por_grupo: bool = True,
    n_folds: int = N_FOLDS,
    semente: int = SEMENTE,
) -> np.ndarray:
    """Probabilidade out-of-fold de cada linha.

    Com `por_grupo=True`, todas as linhas da mesma medição ficam na mesma dobra;
    é a única forma de medir generalização para medições novas.
    """
    X, y = matriz(base, colunas)
    if por_grupo:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semente)
        grupos = chave_de_grupo(base)
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semente)
        grupos = None

    return cross_val_predict(
        criar_modelo(),
        X,
        y,
        cv=cv,
        groups=grupos,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]


def comparar_splits(base: pd.DataFrame, colunas: list[str] | None = None) -> pd.DataFrame:
    """Métricas com split aleatório e com split agrupado, lado a lado."""
    escolhidas = FEATURES if colunas is None else colunas
    linhas = []
    for rotulo, por_grupo in (("aleatório", False), ("agrupado por medição", True)):
        probabilidade = probabilidades_oof(base, escolhidas, por_grupo=por_grupo)
        avaliacao = metricas(base["diabetes"], probabilidade, 0.5)
        linhas.append(
            {
                "split": rotulo,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "f1": avaliacao["f1"],
                "roc_auc": avaliacao["roc_auc"],
                "pr_auc": avaliacao["pr_auc"],
            }
        )
    return pd.DataFrame(linhas).set_index("split")


def ablacao(base: pd.DataFrame) -> pd.DataFrame:
    """Quanto cada variável acrescenta, sempre com validação agrupada."""
    linhas = []
    for rotulo, colunas in subconjuntos().items():
        probabilidade = probabilidades_oof(base, colunas, por_grupo=True)
        avaliacao = metricas(base["diabetes"], probabilidade, 0.5)
        linhas.append(
            {
                "features": rotulo,
                "colunas": len(colunas),
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "roc_auc": avaliacao["roc_auc"],
                "pr_auc": avaliacao["pr_auc"],
            }
        )
    return pd.DataFrame(linhas).set_index("features")


def treinar_final(base: pd.DataFrame, colunas: list[str] | None = None) -> GaussianNB:
    """Treina o modelo em 100% da base, com as colunas escolhidas."""
    X, y = matriz(base, colunas)
    return criar_modelo().fit(X, y)


def parametros_por_classe(modelo: GaussianNB, colunas: list[str] | None = None) -> pd.DataFrame:
    """Médias e variâncias aprendidas por classe — a parte interpretável do NB."""
    nomes = FEATURES if colunas is None else list(colunas)
    classes = list(modelo.classes_)
    linhas = []
    for indice, feature in enumerate(nomes):
        linhas.append(
            {
                "variavel": feature,
                "media_sem": float(modelo.theta_[classes.index(0), indice]),
                "media_com": float(modelo.theta_[classes.index(1), indice]),
                "variancia_sem": float(modelo.var_[classes.index(0), indice]),
                "variancia_com": float(modelo.var_[classes.index(1), indice]),
            }
        )
    return pd.DataFrame(linhas).set_index("variavel")
