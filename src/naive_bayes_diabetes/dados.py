"""Leitura, normalização e validação do dataset oficial de diabetes.

O CSV do desafio tem 995 linhas e três colunas: `glicemia`, `pressao_arterial`
e `diabetes`. A base é pequena e contém muitas medições repetidas — 150 pares
distintos para 995 linhas —, então o módulo também expõe a chave de grupo usada
na validação cruzada para impedir vazamento entre treino e teste.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

COLUNAS = ["glicemia", "pressao_arterial", "diabetes"]
FEATURES = ["glicemia", "pressao_arterial"]
ALVO = "diabetes"

MAPA_DE_NOMES = {
    "glicemia": "glicemia",
    "pressao_arterial": "pressao_arterial",
    "pressao": "pressao_arterial",
    "diabetes": "diabetes",
}

LIMITES = {
    "glicemia": (10.0, 600.0),
    "pressao_arterial": (20.0, 300.0),
}


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def _sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize("NFKD", str(texto))
    return "".join(caractere for caractere in decomposto if not unicodedata.combining(caractere))


def _chave(texto: str) -> str:
    limpo = _sem_acento(texto).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", limpo).strip("_")


def _normalizar_colunas(base: pd.DataFrame) -> pd.DataFrame:
    renomear = {}
    for coluna in base.columns:
        chave = _chave(coluna)
        if chave in MAPA_DE_NOMES:
            renomear[coluna] = MAPA_DE_NOMES[chave]
    base = base.rename(columns=renomear)

    faltando = [coluna for coluna in COLUNAS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")
    return base[COLUNAS]


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê, normaliza e valida o CSV de diabetes."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = _normalizar_colunas(pd.read_csv(origem))

    for coluna in COLUNAS:
        convertida = pd.to_numeric(base[coluna], errors="coerce")
        if convertida.isna().any() and not base[coluna].isna().any():
            raise ErroDeDados(f"A coluna {coluna} tem valores não numéricos.")
        base[coluna] = convertida

    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, alvo inválido, valor fora de faixa ou base pequena."""
    faltando = [coluna for coluna in COLUNAS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")
    if base[COLUNAS].isna().any().any():
        raise ErroDeDados("A base tem valores nulos ou não numéricos.")
    if not set(base[ALVO].unique()) <= {0, 1}:
        raise ErroDeDados("A coluna diabetes só pode ter 0 ou 1.")
    if not pd.api.types.is_numeric_dtype(base[ALVO]):
        raise ErroDeDados("A coluna diabetes precisa ser numérica.")

    for coluna, (minimo, maximo) in LIMITES.items():
        if base[coluna].min() < minimo or base[coluna].max() > maximo:
            raise ErroDeDados(f"{coluna} fora da faixa plausível ({minimo} a {maximo}).")

    if len(base) < 100:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def taxa_de_diabetes(base: pd.DataFrame) -> float:
    """Proporção de casos positivos."""
    return float(base[ALVO].mean())


def chave_de_grupo(base: pd.DataFrame) -> pd.Series:
    """Identifica a medição (glicemia, pressão), repetida em várias linhas.

    A mesma medição pode aparecer com rótulos diferentes; manter o grupo unido
    na validação cruzada evita que o modelo seja avaliado em cima do que já viu.
    """
    return (
        base["glicemia"].astype(int).astype(str)
        + "_"
        + base["pressao_arterial"].astype(int).astype(str)
    )


def pares_de_medicao(base: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por medição distinta, com contagem e taxa de diabetes."""
    tabela = (
        base.groupby(FEATURES)[ALVO]
        .agg(linhas="count", taxa="mean", rotulos="nunique")
        .reset_index()
    )
    return tabela.sort_values("linhas", ascending=False)


def resumo_duplicatas(base: pd.DataFrame) -> dict[str, int]:
    """Quantifica a repetição de medições e os rótulos conflitantes."""
    grupos = base.groupby(FEATURES)[ALVO]
    conflitantes = grupos.nunique() > 1
    return {
        "linhas": int(len(base)),
        "pares_unicos": int(grupos.ngroups),
        "linhas_repetidas": int(len(base) - grupos.ngroups),
        "duplicadas_completas": int(base.duplicated().sum()),
        "pares_conflitantes": int(conflitantes.sum()),
        "linhas_conflitantes": int(grupos.size()[conflitantes].sum()),
    }
