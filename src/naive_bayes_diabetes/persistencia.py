"""Persistência do modelo treinado e do model card."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.naive_bayes import GaussianNB

from .dados import FEATURES, resumo_duplicatas
from .modelo import parametros_por_classe


def salvar_modelo(
    modelo: GaussianNB,
    limiar: float,
    avaliacao: dict[str, float],
    base,
    pasta: str | Path,
    sensibilidade_alvo: float = 0.90,
) -> tuple[Path, Path]:
    """Salva o modelo joblib e um model card legível em JSON."""
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.joblib"
    caminho_card = destino / "model_card.json"
    joblib.dump(modelo, caminho_modelo)

    parametros = parametros_por_classe(modelo)
    card = {
        "algoritmo": "GaussianNB",
        "features": list(FEATURES),
        "classes": [int(classe) for classe in modelo.classes_],
        "limiar": float(limiar),
        "sensibilidade_alvo": float(sensibilidade_alvo),
        "validacao": {
            "esquema": "StratifiedGroupKFold",
            "folds": 5,
            "agrupamento": "glicemia + pressao_arterial",
            "observacao": (
                "Métricas out-of-fold; o limiar é escolhido para sensibilidade mínima "
                "e deve ser recalibrado em outra amostra."
            ),
        },
        "metricas_out_of_fold": {
            chave: (int(valor) if chave in {"tn", "fp", "fn", "tp"} else float(valor))
            for chave, valor in avaliacao.items()
            if isinstance(valor, (int, float))
        },
        "parametros": {
            variavel: {
                "media_sem": float(linha["media_sem"]),
                "media_com": float(linha["media_com"]),
                "variancia_sem": float(linha["variancia_sem"]),
                "variancia_com": float(linha["variancia_com"]),
            }
            for variavel, linha in parametros.iterrows()
        },
        "dataset": resumo_duplicatas(base),
        "limitacoes": [
            "Base sintética, pequena e com 150 medições distintas.",
            "820 linhas idênticas e 25 pares com rótulos conflitantes.",
            "O sinal está concentrado na pressão arterial.",
            "O limiar precisa ser recalibrado em outra amostra.",
        ],
        "aviso": (
            "Modelo educacional treinado em 995 registros sintéticos do desafio. "
            "Não é dispositivo médico: não substitui exame clínico nem laudo. "
            "A validação agrupada evita vazamento entre medições repetidas."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path) -> tuple[GaussianNB, dict]:
    """Carrega modelo e model card, falhando cedo se algo estiver ausente."""
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.joblib"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(f"Modelo ou model card ausente em {origem}")

    modelo = joblib.load(caminho_modelo)
    if not isinstance(modelo, GaussianNB):
        raise TypeError("O arquivo não contém um GaussianNB.")
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
