"""Linha de comando do classificador de diabetes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .avaliacao import limiar_para_sensibilidade, metricas
from .dados import LIMITES, carregar, resumo_duplicatas, taxa_de_diabetes
from .modelo import probabilidades_oof, treinar_final, validacao_aninhada
from .persistencia import salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio

SENSIBILIDADE_PADRAO = 0.90


def _carregar(caminho: str) -> pd.DataFrame:
    return carregar(Path(caminho))


def _avaliar(base: pd.DataFrame, alvo: float) -> tuple[dict, dict, float]:
    probabilidade = probabilidades_oof(base, por_grupo=True)
    y = base["diabetes"].to_numpy()
    padrao = metricas(y, probabilidade, 0.5)
    clinico = limiar_para_sensibilidade(y, probabilidade, alvo)
    return padrao, clinico, float(clinico["limiar"])


def _comando_resumo(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    padrao, clinico, _ = _avaliar(base, args.sensibilidade)
    aninhada = validacao_aninhada(base, alvo_sensibilidade=args.sensibilidade)
    metrica_aninhada = aninhada["metricas"]
    duplicatas = resumo_duplicatas(base)

    print(f"registros:              {len(base):,}".replace(",", "."))
    print(f"medições distintas:     {duplicatas['pares_unicos']:,}".replace(",", "."))
    print(f"prevalência:            {taxa_de_diabetes(base):.2%}")
    print(f"ROC-AUC (OOF agrupado): {padrao['roc_auc']:.3f}")
    print(f"PR-AUC:                 {padrao['pr_auc']:.3f}")
    print(
        f"limiar clínico:         {float(clinico['limiar']):.2f} (sens >= {args.sensibilidade:.0%})"
    )
    print(f"sensibilidade:          {clinico['sensibilidade']:.3f}")
    print(f"especificidade:         {clinico['especificidade']:.3f}")
    print(f"precisão:               {clinico['precisao']:.3f}")
    print(
        "aninhada (sens/esp):    "
        f"{float(metrica_aninhada['sensibilidade']):.3f} / "
        f"{float(metrica_aninhada['especificidade']):.3f}"
    )
    print(
        f"custo no limiar:        R$ {clinico['custo_total']:,.2f}".replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(
        args.saida,
        None if args.sem_figuras else args.figuras,
        dados=args.dados,
        sensibilidade_alvo=args.sensibilidade,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    for nome, valor in (("glicemia", args.glicemia), ("pressão", args.pressao)):
        minimo, maximo = LIMITES["glicemia" if nome == "glicemia" else "pressao_arterial"]
        if not minimo <= valor <= maximo:
            raise ValueError(f"{nome} fora da faixa plausível ({minimo} a {maximo}).")

    base = _carregar(args.dados)
    _, _, limiar = _avaliar(base, SENSIBILIDADE_PADRAO)
    modelo = treinar_final(base)
    linha = pd.DataFrame([{"glicemia": args.glicemia, "pressao_arterial": args.pressao}])
    probabilidade = float(modelo.predict_proba(linha)[0, 1])
    decidido = "COM INDICAÇÃO de triagem" if probabilidade >= limiar else "sem indicação"

    print(f"glicemia: {args.glicemia:g} | pressão arterial: {args.pressao:g}")
    print(f"probabilidade de diabetes: {probabilidade:.3f}")
    print(f"limiar clínico:            {limiar:.2f} (sensibilidade >= {SENSIBILIDADE_PADRAO:.0%})")
    print(f"decisão:                   {decidido}")
    print("\nModelo educacional: não substitui exame clínico nem laudo médico.")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    padrao, clinico, limiar = _avaliar(base, args.sensibilidade)
    modelo = treinar_final(base)
    caminho_modelo, caminho_card = salvar_modelo(
        modelo,
        limiar,
        clinico,
        base,
        args.saida,
        sensibilidade_alvo=args.sensibilidade,
    )
    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(f"ROC-AUC:         {padrao['roc_auc']:.3f}")
    print(f"limiar salvo:    {limiar:.2f}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diabetes",
        description="Classificação de diabetes com Gaussian Naive Bayes.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--dados", default=CAMINHO_PADRAO)
    resumo.add_argument("--sensibilidade", type=float, default=SENSIBILIDADE_PADRAO)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.add_argument("--sensibilidade", type=float, default=SENSIBILIDADE_PADRAO)
    relatorio.set_defaults(func=_comando_relatorio)

    prever = sub.add_parser("prever", help="Classifica um paciente.")
    prever.add_argument("--glicemia", type=float, required=True)
    prever.add_argument("--pressao", type=float, required=True)
    prever.add_argument("--dados", default=CAMINHO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    treinar = sub.add_parser("treinar", help="Treina e salva o modelo + model card.")
    treinar.add_argument("--dados", default=CAMINHO_PADRAO)
    treinar.add_argument("--saida", default="models")
    treinar.add_argument("--sensibilidade", type=float, default=SENSIBILIDADE_PADRAO)
    treinar.set_defaults(func=_comando_treinar)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
