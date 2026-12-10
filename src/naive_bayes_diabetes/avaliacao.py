"""Métricas, matriz de confusão e escolha de limiar.

Acurácia sozinha não responde à pergunta clínica: quantos casos a triagem deixa
passar e quantas pessoas saudáveis ela manda para exame. Por isso o projeto
reporta sensibilidade, especificidade e precisão em dois limiares: o padrão de
0,5 e o limiar escolhido para garantir uma sensibilidade mínima.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    roc_auc_score,
)

CUSTO_FALSO_NEGATIVO = 1_000.0
CUSTO_FALSO_POSITIVO = 50.0


def matriz(
    y_real: Sequence[int], probabilidade: Sequence[float], limiar: float = 0.5
) -> np.ndarray:
    """Matriz de confusão [[TN, FP], [FN, TP]] no limiar dado."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    previsto = (prob >= limiar).astype(int)
    return confusion_matrix(real, previsto, labels=[0, 1])


def metricas_de_predicao(
    y_real: Sequence[int],
    previsto: Sequence[int],
    probabilidade: Sequence[float],
) -> dict[str, float]:
    """Métricas a partir de decisões já tomadas (limiar pode variar por linha)."""
    real = np.asarray(y_real, dtype=int)
    decidido = np.asarray(previsto, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    tn, fp, fn, tp = confusion_matrix(real, decidido, labels=[0, 1]).ravel()

    sensibilidade = tp / (tp + fn) if (tp + fn) else 0.0
    especificidade = tn / (tn + fp) if (tn + fp) else 0.0
    precisao = precision_score(real, decidido, zero_division=0)
    prob_segura = np.clip(prob, 1e-12, 1 - 1e-12)

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sensibilidade": float(sensibilidade),
        "especificidade": float(especificidade),
        "precisao": float(precisao),
        "f1": float(f1_score(real, decidido, zero_division=0)),
        "acuracia": float(accuracy_score(real, decidido)),
        "acuracia_balanceada": float(balanced_accuracy_score(real, decidido)),
        "roc_auc": float(roc_auc_score(real, prob)),
        "pr_auc": float(average_precision_score(real, prob)),
        "brier": float(brier_score_loss(real, prob)),
        "log_loss": float(log_loss(real, prob_segura)),
        "custo_total": float(fn * CUSTO_FALSO_NEGATIVO + fp * CUSTO_FALSO_POSITIVO),
    }


def metricas(
    y_real: Sequence[int], probabilidade: Sequence[float], limiar: float = 0.5
) -> dict[str, float]:
    """Todas as métricas relevantes para um limiar, mais as independentes dele."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    previsto = (prob >= limiar).astype(int)
    resultado = metricas_de_predicao(real, previsto, prob)
    resultado["limiar"] = float(limiar)
    return resultado


def tabela_limiares(y_real: Sequence[int], probabilidade: Sequence[float]) -> pd.DataFrame:
    """Métricas para cada limiar em que a decisão pode mudar."""
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    limiares = np.unique(np.round(np.concatenate([[0.0], prob, [1.0]]), 6))
    linhas = [metricas(real, prob, float(limiar)) for limiar in limiares]
    colunas = [
        "limiar",
        "sensibilidade",
        "especificidade",
        "precisao",
        "f1",
        "acuracia",
        "acuracia_balanceada",
        "custo_total",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    tabela = pd.DataFrame(linhas)
    tabela["custo_total"] = (
        tabela["fn"] * CUSTO_FALSO_NEGATIVO + tabela["fp"] * CUSTO_FALSO_POSITIVO
    )
    return tabela[colunas]


def limiar_para_sensibilidade(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    alvo: float = 0.90,
) -> dict[str, float]:
    """Maior limiar que ainda garante a sensibilidade mínima.

    Entre os limiares que atingem o alvo, escolhe o de maior especificidade
    (e, no empate, o mais alto). É uma política clínica explícita: primeiro não
    deixar passar casos, depois reduzir alarmes falsos.
    """
    if not 0 < alvo <= 1:
        raise ValueError("O alvo de sensibilidade precisa estar entre 0 e 1.")

    tabela = tabela_limiares(y_real, probabilidade)
    elegiveis = tabela[tabela["sensibilidade"] >= alvo]
    if elegiveis.empty:
        return metricas(y_real, probabilidade, 0.0)

    melhor = elegiveis.sort_values(["especificidade", "limiar"], ascending=[False, False]).iloc[0]
    return metricas(y_real, probabilidade, float(melhor["limiar"]))


def melhor_limiar_por_custo(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    custo_falso_negativo: float = CUSTO_FALSO_NEGATIVO,
    custo_falso_positivo: float = CUSTO_FALSO_POSITIVO,
) -> dict[str, float]:
    """Limiar que minimiza o custo esperado com os custos informados."""
    if custo_falso_negativo < 0 or custo_falso_positivo < 0:
        raise ValueError("Os custos não podem ser negativos.")

    tabela = tabela_limiares(y_real, probabilidade)
    tabela = tabela.assign(
        custo=custo_falso_negativo * tabela["fn"] + custo_falso_positivo * tabela["fp"]
    )
    melhor = tabela.sort_values(["custo", "limiar"], ascending=[True, False]).iloc[0]
    return metricas(y_real, probabilidade, float(melhor["limiar"]))
