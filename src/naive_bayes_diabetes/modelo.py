"""Modelo Gaussian Naive Bayes e validação honesta para uma base com repetições.

A base tem 995 linhas, mas só 150 medições distintas de (glicemia, pressão).
Um split aleatório comum coloca a mesma medição em treino e teste, e o modelo
parece melhor do que é. A validação padrão aqui é `StratifiedGroupKFold`, com o
grupo sendo a própria medição.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .avaliacao import limiar_para_sensibilidade, metricas, metricas_de_predicao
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


def comparar_modelos(base: pd.DataFrame) -> pd.DataFrame:
    """GaussianNB contra uma alternativa razoável e duas políticas triviais.

    A regressão logística usa as mesmas duas variáveis, com padronização. As
    políticas triviais mostram por que sensibilidade ou especificidade isoladas
    não bastam: cada uma maximiza um lado e zera o outro.
    """
    X, y = matriz(base)
    grupos = chave_de_grupo(base)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMENTE)

    modelos = {
        "GaussianNB": criar_modelo(),
        "Regressão logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000)),
    }
    linhas = []
    for nome, modelo in modelos.items():
        probabilidade = cross_val_predict(
            modelo, X, y, cv=cv, groups=grupos, method="predict_proba", n_jobs=1
        )[:, 1]
        avaliacao = metricas(y, probabilidade, 0.5)
        linhas.append(
            {
                "modelo": nome,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "roc_auc": avaliacao["roc_auc"],
                "brier": avaliacao["brier"],
            }
        )

    for nome, valor in (("Sempre negativo", 0.0), ("Sempre positivo", 1.0)):
        avaliacao = metricas(y, np.full(len(y), valor), 0.5)
        linhas.append(
            {
                "modelo": nome,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "roc_auc": avaliacao["roc_auc"],
                "brier": avaliacao["brier"],
            }
        )
    return pd.DataFrame(linhas).set_index("modelo")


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


def validacao_repetida(
    base: pd.DataFrame,
    limiar: float = 0.5,
    repeticoes: int = 5,
    n_folds: int = N_FOLDS,
) -> pd.DataFrame:
    """Repete a validação agrupada com partições diferentes.

    Mede a estabilidade do ponto operacional: o limiar é fixo, então a variação
    de sensibilidade e especificidade é efeito da partição, não do corte.
    """
    if repeticoes < 2:
        raise ValueError("Use pelo menos duas repetições.")

    y = base["diabetes"].to_numpy()
    linhas = []
    for semente in range(repeticoes):
        probabilidade = probabilidades_oof(base, por_grupo=True, n_folds=n_folds, semente=semente)
        avaliacao = metricas(y, probabilidade, limiar)
        linhas.append(
            {
                "semente": semente,
                "acuracia": avaliacao["acuracia"],
                "sensibilidade": avaliacao["sensibilidade"],
                "especificidade": avaliacao["especificidade"],
                "precisao": avaliacao["precisao"],
                "roc_auc": avaliacao["roc_auc"],
            }
        )
    return pd.DataFrame(linhas).set_index("semente")


def validacao_aninhada(
    base: pd.DataFrame,
    alvo_sensibilidade: float = 0.90,
    n_folds: int = N_FOLDS,
    n_folds_internos: int = N_FOLDS,
    semente: int = SEMENTE,
) -> dict[str, object]:
    """Avalia o procedimento completo: escolher o limiar e decidir fora da amostra.

    Na validação aparente, o limiar é escolhido nas mesmas probabilidades em que é
    avaliado. Aqui, cada fold externo escolhe o limiar com validação interna no
    treino e só então decide o fold de teste. É a estimativa honesta da política
    "sensibilidade ≥ alvo" — não do número escolhido a posteriori.
    """
    X, y = matriz(base)
    grupos = chave_de_grupo(base).to_numpy()
    externo = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semente)
    probabilidade = np.full(len(y), np.nan)
    limiar_por_linha = np.full(len(y), np.nan)
    limiares = []

    for treino, teste in externo.split(X, y, grupos):
        interno = StratifiedGroupKFold(
            n_splits=n_folds_internos, shuffle=True, random_state=semente
        )
        prob_interna = cross_val_predict(
            criar_modelo(),
            X.iloc[treino],
            y[treino],
            groups=grupos[treino],
            cv=interno,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        limiar = limiar_para_sensibilidade(y[treino], prob_interna, alvo_sensibilidade)["limiar"]
        modelo = criar_modelo().fit(X.iloc[treino], y[treino])
        probabilidade[teste] = modelo.predict_proba(X.iloc[teste])[:, 1]
        limiar_por_linha[teste] = limiar
        limiares.append(float(limiar))

    previsto = (probabilidade >= limiar_por_linha).astype(int)
    avaliacao = metricas_de_predicao(y, previsto, probabilidade)
    avaliacao["limiar_mediano"] = float(np.median(limiares))
    return {
        "metricas": avaliacao,
        "limiares": limiares,
        "probabilidade": probabilidade,
    }


def erros_por_resultado(
    base: pd.DataFrame,
    probabilidade: Sequence[float],
    limiar: float = 0.5,
) -> pd.DataFrame:
    """Perfil clínico de TP, FN, FP e TN no limiar escolhido."""
    y = base["diabetes"].to_numpy()
    prob = np.asarray(probabilidade, dtype=float)
    previsto = (prob >= limiar).astype(int)
    resultado = np.select(
        [
            (y == 1) & (previsto == 1),
            (y == 1) & (previsto == 0),
            (y == 0) & (previsto == 1),
            (y == 0) & (previsto == 0),
        ],
        ["TP", "FN", "FP", "TN"],
        default="?",
    )

    recorte = base.assign(resultado=resultado)
    tabela = recorte.groupby("resultado").agg(
        n=("diabetes", "size"),
        pressao_mediana=("pressao_arterial", "median"),
        pressao_minima=("pressao_arterial", "min"),
        pressao_maxima=("pressao_arterial", "max"),
        glicemia_mediana=("glicemia", "median"),
    )
    return tabela.reindex(["TP", "FN", "FP", "TN"]).dropna(how="all")
