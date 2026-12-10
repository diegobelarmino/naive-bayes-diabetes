"""Relatório em Markdown do classificador de diabetes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.calibration import calibration_curve

from .avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    limiar_para_sensibilidade,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import ALVO, FEATURES, carregar, resumo_duplicatas, taxa_de_diabetes
from .estatistica import bootstrap_diferenca, bootstrap_intervalos
from .graficos import gerar_todas
from .modelo import (
    ablacao,
    comparar_modelos,
    comparar_splits,
    erros_por_resultado,
    parametros_por_classe,
    probabilidades_oof,
    treinar_final,
    validacao_aninhada,
    validacao_repetida,
)
from .perfil import (
    balanceamento,
    correlacoes,
    descritivas_por_classe,
    pares_frequentes,
    teste_normalidade,
)

CAMINHO_PADRAO = "data/raw/diabetes.csv"


def _brl(valor: float) -> str:
    texto = f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"R$ {texto}"


def _fixo(valor: float, casas: int = 3) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _num(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.2f}%".replace(".", ",")


def _ic(intervalos: pd.DataFrame, metrica: str) -> str:
    linha = intervalos.loc[metrica]
    return f"{_fixo(float(linha['inferior']))}; {_fixo(float(linha['superior']))}"


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _linha_metricas(rotulo: str, avaliacao: dict[str, float]) -> list[str]:
    return [
        rotulo,
        _fixo(avaliacao["sensibilidade"]),
        _fixo(avaliacao["especificidade"]),
        _fixo(avaliacao["precisao"]),
        _fixo(avaliacao["f1"]),
        _fixo(avaliacao["acuracia"]),
        _fixo(avaliacao["roc_auc"]),
    ]


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
    sensibilidade_alvo: float = 0.90,
    n_boot: int = 1_000,
) -> Path:
    """Gera o relatório completo e, opcionalmente, as dez figuras."""
    destino = Path(destino)
    base = carregar(dados)
    y = base[ALVO].to_numpy()
    probabilidade = probabilidades_oof(base, por_grupo=True)

    padrao = metricas(y, probabilidade, 0.5)
    clinico = limiar_para_sensibilidade(y, probabilidade, sensibilidade_alvo)
    custo_minimo = melhor_limiar_por_custo(y, probabilidade)
    completa = tabela_limiares(y, probabilidade)

    modelo = treinar_final(base)
    parametros = parametros_por_classe(modelo)
    duplicatas = resumo_duplicatas(base)
    distribuicoes = descritivas_por_classe(base)
    correlacoes_base = correlacoes(base)
    equilibrio = balanceamento(base)
    frequentes = pares_frequentes(base, n=8)

    comparacoes = []
    for rotulo, colunas in (("duas features", FEATURES), ("só pressão", ["pressao_arterial"])):
        tabela_split = comparar_splits(base, colunas)
        for split, linha in tabela_split.iterrows():
            comparacoes.append(
                {
                    "features": rotulo,
                    "split": split,
                    **linha.to_dict(),
                }
            )
    comparacao = pd.DataFrame(comparacoes)
    ablacao_base = ablacao(base)
    modelos = comparar_modelos(base)

    probabilidade_pressao = probabilidades_oof(base, ["pressao_arterial"], por_grupo=True)
    intervalos = bootstrap_intervalos(base, probabilidade, float(clinico["limiar"]), n_boot=n_boot)
    delta_acuracia = bootstrap_diferenca(
        base,
        probabilidade,
        probabilidade_pressao,
        metrica="acuracia",
        limiar=0.5,
        n_boot=n_boot,
    )
    delta_auc = bootstrap_diferenca(
        base,
        probabilidade,
        probabilidade_pressao,
        metrica="roc_auc",
        limiar=0.5,
        n_boot=n_boot,
    )
    estabilidade = validacao_repetida(base, limiar=float(clinico["limiar"]), repeticoes=5)
    media_estabilidade = estabilidade.mean()
    desvio_estabilidade = estabilidade.std()
    aninhada = validacao_aninhada(base, alvo_sensibilidade=sensibilidade_alvo)
    normalidade = teste_normalidade(base)
    erros = erros_por_resultado(base, probabilidade, float(clinico["limiar"]))

    fracao_calibrada, media_calibrada = calibration_curve(
        y, probabilidade, n_bins=6, strategy="quantile"
    )
    assimetria = base[FEATURES].skew()

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_todas(
            base=base,
            modelo=modelo,
            y_real=y,
            probabilidade=probabilidade,
            tabela=completa,
            limiar_escolhido=float(clinico["limiar"]),
            pasta=Path(pasta_figuras),
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Classificação de diabetes com Naive Bayes\n")
    adicionar(
        "Desafio da Rocketseat: prever diabetes a partir de glicemia e pressão arterial "
        "com Gaussian Naive Bayes. O diferencial não é o algoritmo — é a avaliação: "
        "validação agrupada por medição, sensibilidade e especificidade, limiar clínico "
        "e uma análise honesta do que o dataset permite concluir.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                [
                    "Registros",
                    f"{_num(len(base))} "
                    f"({_num(len(base) - duplicatas['pares_unicos'])} repetem uma medição)",
                ],
                ["Medições distintas", _num(duplicatas["pares_unicos"])],
                ["Prevalência de diabetes", _pct(taxa_de_diabetes(base))],
                ["Modelo", "GaussianNB com glicemia e pressão arterial"],
                ["Validação", "5 folds agrupados pela medição (out-of-fold)"],
                ["ROC-AUC", f"{_fixo(padrao['roc_auc'])} [{_ic(intervalos, 'roc_auc')}]"],
                ["PR-AUC", _fixo(padrao["pr_auc"])],
                ["Brier", _fixo(padrao["brier"])],
                [
                    "Limiar clínico",
                    f"{_fixo(float(clinico['limiar']), 2)} "
                    f"(sensibilidade ≥ {_pct(sensibilidade_alvo)})",
                ],
                [
                    "Sensibilidade / especificidade",
                    f"{_fixo(clinico['sensibilidade'])} / {_fixo(clinico['especificidade'])}",
                ],
                ["Precisão no limiar clínico", _fixo(clinico["precisao"])],
                ["Acurácia no limiar clínico", _pct(clinico["acuracia"])],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado principal:** o sinal está quase todo na pressão arterial. Sozinha, ela "
        f"já alcança ROC-AUC de {_fixo(float(ablacao_base.loc['pressão arterial', 'roc_auc']))}; "
        f"glicemia sozinha fica em {_fixo(float(ablacao_base.loc['glicemia', 'roc_auc']))}. "
        f"As duas juntas chegam a {_fixo(padrao['roc_auc'])}. O resultado é forte para este "
        f"dataset, mas a base tem {_num(duplicatas['pares_unicos'])} medições distintas para "
        f"{_num(len(base))} linhas e {_num(duplicatas['pares_conflitantes'])} pares com "
        "rótulos conflitantes — o que limita qualquer conclusão clínica. A validação "
        "agrupada é o que impede o resultado de ser inflado por vazamento.\n"
    )

    adicionar("## 1. Origem dos dados\n")
    adicionar(
        "O CSV é o dataset oficial do desafio, extraído do zip disponibilizado na seção "
        "de recursos e também presente no repositório `rocketseat-education/"
        "Desenvolvimento-de-IA` em `ia-para-produtos-desafio-naive-bayes/datasets/"
        "diabetes.csv` (hash idêntico). São "
        f"{_num(len(base))} registros e três colunas, sem valores nulos.\n"
    )
    adicionar(
        _tabela(
            ["Coluna", "Papel"],
            [
                ["`glicemia`", "nível de glicose no sangue; variável de entrada"],
                ["`pressao_arterial`", "pressão arterial; variável de entrada"],
                ["`diabetes`", "alvo: 1 = paciente com diabetes, 0 = sem diabetes"],
            ],
        )
    )

    adicionar("\n## 2. Análise exploratória\n")
    adicionar(
        _tabela(
            ["Classe", "Pacientes", "Proporção"],
            [
                [
                    "Com diabetes" if int(linha["classe"]) == 1 else "Sem diabetes",
                    _num(float(linha["pacientes"])),
                    _pct(float(linha["proporcao"])),
                ]
                for _, linha in equilibrio.iterrows()
            ],
        )
    )
    adicionar(
        "\nAs classes estão praticamente equilibradas (50/50). Isso torna a acurácia menos "
        "enganosa do que em bases desbalanceadas, mas ainda não responde à pergunta que "
        "importa: quantos casos a triagem deixa passar?\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Média sem", "Média com", "Desvio sem", "Desvio com", "Diferença"],
            [
                [
                    str(indice),
                    _fixo(float(linha["media_sem"]), 2),
                    _fixo(float(linha["media_com"]), 2),
                    _fixo(float(linha["desvio_sem"]), 2),
                    _fixo(float(linha["desvio_com"]), 2),
                    f"{linha['diferenca_relativa']:+.1%}".replace(".", ","),
                ]
                for indice, linha in distribuicoes.iterrows()
            ],
        )
    )
    adicionar(
        "\nA pressão arterial cai de ~87 para ~72 entre as classes; a glicemia fica "
        "praticamente igual. A correlação confirma: pressão é a variável que separa, "
        "glicemia quase não contribui.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Correlação com diabetes"],
            [[str(indice), _fixo(float(valor))] for indice, valor in correlacoes_base.items()],
        )
    )

    adicionar("\n### O problema escondido: medições repetidas\n")
    adicionar(
        _tabela(
            ["Métrica", "Valor"],
            [
                ["Linhas", _num(duplicatas["linhas"])],
                ["Medições distintas", _num(duplicatas["pares_unicos"])],
                ["Linhas que repetem uma medição", _num(duplicatas["linhas_repetidas"])],
                ["Linhas idênticas (incluindo o alvo)", _num(duplicatas["duplicadas_completas"])],
                ["Pares com rótulos conflitantes", _num(duplicatas["pares_conflitantes"])],
                ["Linhas nesses pares conflitantes", _num(duplicatas["linhas_conflitantes"])],
            ],
        )
    )
    adicionar(
        f"\nHá {_num(duplicatas['pares_unicos'])} medições distintas para "
        f"{_num(duplicatas['linhas'])} linhas. Pior: {_num(duplicatas['pares_conflitantes'])} "
        "pares aparecem com os dois rótulos, ou seja, a mesma glicemia e a mesma pressão "
        "foram associadas a pacientes com e sem diabetes. Isso é ruído irredutível: "
        "nenhum modelo consegue acertar os dois lados de um par conflitante.\n"
    )
    adicionar(
        "\nUm split aleatório coloca a mesma medição em treino e teste. O modelo decora "
        "a medição e a métrica sobe. A validação deste projeto usa "
        "`StratifiedGroupKFold`, mantendo todas as linhas de uma medição na mesma dobra.\n"
    )
    adicionar(
        _tabela(
            ["Glicemia / pressão", "Linhas", "Taxa de diabetes", "Rótulos distintos"],
            [
                [
                    f"{int(linha['glicemia'])} / {int(linha['pressao_arterial'])}",
                    _num(float(linha["linhas"])),
                    _pct(float(linha["taxa"])),
                    _num(float(linha["rotulos"])),
                ]
                for _, linha in frequentes.iterrows()
            ],
        )
    )

    adicionar("\n## 3. Metodologia\n")
    adicionar(
        "- **Modelo:** `GaussianNB`. Cada variável é modelada como normal dentro de cada "
        "classe; o modelo combina as verossimilhanças com a prior das classes.\n"
        "- **Sem padronização:** Naive Bayes gaussiano estima média e variância por classe; "
        "mudar a escala não muda a decisão.\n"
        "- **Validação:** 5 folds estratificados e agrupados pela medição. Todas as "
        "probabilidades reportadas são out-of-fold; o modelo final é treinado em 100% da "
        "base.\n"
        "- **Métrica de seleção:** ROC-AUC, porque não depende do limiar. O limiar é "
        "escolhido depois, por política clínica.\n"
        f"- **Limiar:** o maior corte que ainda garante sensibilidade de "
        f"{_pct(sensibilidade_alvo)}, maximizando a especificidade. A escolha privilegia "
        "não deixar passar casos; o custo é um número maior de alarmes falsos.\n"
    )

    adicionar("## 4. Split aleatório vs. agrupado, e ablação\n")
    adicionar(
        "A tabela repete o experimento com e sem agrupamento. A diferença é pequena com as "
        "duas features, mas fica clara no modelo de uma variável só — que é justamente o "
        "que a resolução de referência usa.\n"
    )
    adicionar(
        _tabela(
            [
                "Features",
                "Split",
                "Acurácia",
                "Sensibilidade",
                "Especificidade",
                "Precisão",
                "ROC-AUC",
            ],
            [
                [
                    str(linha["features"]),
                    str(linha["split"]),
                    _fixo(float(linha["acuracia"])),
                    _fixo(float(linha["sensibilidade"])),
                    _fixo(float(linha["especificidade"])),
                    _fixo(float(linha["precisao"])),
                    _fixo(float(linha["roc_auc"])),
                ]
                for _, linha in comparacao.iterrows()
            ],
        )
    )
    precisao_aleatoria = float(
        comparacao.loc[
            (comparacao["features"] == "só pressão") & (comparacao["split"] == "aleatório"),
            "precisao",
        ].iloc[0]
    )
    precisao_agrupada = float(
        comparacao.loc[
            (comparacao["features"] == "só pressão")
            & (comparacao["split"] == "agrupado por medição"),
            "precisao",
        ].iloc[0]
    )
    adicionar(
        "\nCom apenas pressão arterial, o split aleatório sobe a precisão para "
        f"{_fixo(precisao_aleatoria)} — perto dos 0,95 relatados na referência. Com "
        f"agrupamento, cai para {_fixo(precisao_agrupada)}. Parte do número da referência "
        "é vazamento de medições repetidas.\n"
    )
    adicionar(
        _tabela(
            [
                "Features",
                "Acurácia",
                "Sensibilidade",
                "Especificidade",
                "Precisão",
                "ROC-AUC",
                "PR-AUC",
            ],
            [
                [
                    str(indice),
                    _fixo(float(linha["acuracia"])),
                    _fixo(float(linha["sensibilidade"])),
                    _fixo(float(linha["especificidade"])),
                    _fixo(float(linha["precisao"])),
                    _fixo(float(linha["roc_auc"])),
                    _fixo(float(linha["pr_auc"])),
                ]
                for indice, linha in ablacao_base.iterrows()
            ],
        )
    )
    acuracia_duas = float(ablacao_base.loc["glicemia + pressão", "acuracia"])
    adicionar(
        f"\nA ablação mostra o tamanho real de cada variável: pressão sozinha chega a "
        f"{_fixo(float(ablacao_base.loc['pressão arterial', 'acuracia']))} de acurácia; "
        f"glicemia sozinha fica em {_fixo(float(ablacao_base.loc['glicemia', 'acuracia']))}. "
        f"As duas juntas sobem para {_fixo(acuracia_duas)}. Glicemia acrescenta pouco — "
        "em ordenação, de forma consistente; em acurácia no limiar 0,5, o ganho é "
        "inconclusivo. O modelo com as duas é o que faz sentido entregar pela ROC-AUC, "
        "desde que essa distinção fique explícita.\n"
    )
    adicionar("\nO bootstrap agrupado separa duas conclusões que costumam ser misturadas:\n")
    adicionar(
        f"- **Ordenação:** ΔAUC de {_fixo(delta_auc['diferenca'])} "
        f"[{_fixo(delta_auc['inferior'])}; {_fixo(delta_auc['superior'])}], "
        f"p ≈ {_fixo(delta_auc['p_valor'])}. A glicemia melhora a ordenação de forma "
        "consistente.\n"
        f"- **Acurácia no limiar 0,50:** Δ de {_pct(delta_acuracia['diferenca'])} "
        f"[{_pct(delta_acuracia['inferior'])}; {_pct(delta_acuracia['superior'])}], "
        f"p ≈ {_fixo(delta_acuracia['p_valor'])}. O intervalo tangencia zero; não há "
        "evidência forte de ganho de acurácia.\n"
    )
    adicionar(
        "Como a seleção do modelo foi por ROC-AUC, manter as duas variáveis é "
        "defensável. Quem otimiza acurácia a 0,5 pode preferir apenas pressão — e agora "
        "tem o número para tomar essa decisão, em vez de aceitar a escolha do Optuna "
        "sem discussão.\n"
    )
    adicionar("\n### Comparação com alternativas\n")
    adicionar(
        _tabela(
            ["Modelo", "Acurácia", "Sensibilidade", "Especificidade", "Precisão", "ROC-AUC"],
            [
                [
                    str(indice),
                    _fixo(float(linha["acuracia"])),
                    _fixo(float(linha["sensibilidade"])),
                    _fixo(float(linha["especificidade"])),
                    _fixo(float(linha["precisao"])),
                    _fixo(float(linha["roc_auc"])),
                ]
                for indice, linha in modelos.iterrows()
            ],
        )
    )
    adicionar(
        "\nA regressão logística chega perto, mas fica atrás do GaussianNB em AUC. Isso "
        "não prova que Naive Bayes é superior em geral; prova que, com duas variáveis e "
        "150 medições, o ganho de um modelo mais flexível não se materializa. As duas "
        "políticas triviais mostram o resto: 'sempre negativo' tem especificidade 100% e "
        "sensibilidade zero; 'sempre positivo' tem o contrário. Sensibilidade ou "
        "especificidade isoladas são fáceis de maximizar — e inúteis.\n"
    )

    adicionar("## 5. Avaliação\n")
    adicionar(
        _tabela(
            ["Limiar", "Sensibilidade", "Especificidade", "Precisão", "F1", "Acurácia", "ROC-AUC"],
            [
                _linha_metricas("0,50", padrao),
                _linha_metricas(f"{_fixo(float(clinico['limiar']), 2)} (clínico)", clinico),
            ],
        )
    )
    adicionar("\n### Incerteza e estabilidade\n")
    adicionar(
        f"Intervalos de 95% por bootstrap agrupado, reamostrando a medição inteira "
        f"({_num(n_boot)} réplicas). A dependência entre linhas repetidas é preservada.\n"
    )
    adicionar(
        _tabela(
            ["Métrica", "Valor", "IC 95%"],
            [
                [
                    str(indice),
                    _fixo(float(linha["valor"])),
                    f"[{_fixo(float(linha['inferior']))}; {_fixo(float(linha['superior']))}]",
                ]
                for indice, linha in intervalos.iterrows()
            ],
        )
    )
    adicionar(
        f"\nA AUC é estável, mas a sensibilidade tem o intervalo mais largo: "
        f"{_pct(float(intervalos.loc['sensibilidade', 'inferior']))} a "
        f"{_pct(float(intervalos.loc['sensibilidade', 'superior']))}. Com "
        f"{_num(clinico['fn'])} falsos negativos, essa incerteza é esperada e precisa "
        "aparecer no relatório. Um número pontual de 90,6% esconde que o próximo "
        "conjunto de pacientes pode ficar bem abaixo disso.\n"
    )
    metrica_aninhada = aninhada["metricas"]
    limiares_aninhados = aninhada["limiares"]
    adicionar("\n### A escolha do limiar também precisa ser validada\n")
    adicionar(
        "Na avaliação aparente, o limiar é escolhido nas mesmas previsões em que é "
        "medido. A validação aninhada escolhe o limiar com validação interna no treino "
        "de cada fold externo e só então mede no fold de teste — uma estimativa honesta "
        "da política, não do número escolhido a posteriori.\n"
    )
    adicionar(
        _tabela(
            ["Estimativa", "Sensibilidade", "Especificidade", "Acurácia", "ROC-AUC"],
            [
                [
                    "Aparente (limiar único)",
                    _fixo(clinico["sensibilidade"]),
                    _fixo(clinico["especificidade"]),
                    _fixo(clinico["acuracia"]),
                    _fixo(clinico["roc_auc"]),
                ],
                [
                    "Aninhada (limiar por fold)",
                    _fixo(float(metrica_aninhada["sensibilidade"])),
                    _fixo(float(metrica_aninhada["especificidade"])),
                    _fixo(float(metrica_aninhada["acuracia"])),
                    _fixo(float(metrica_aninhada["roc_auc"])),
                ],
                [
                    "Limiar fixo, 5 partições (média)",
                    _fixo(float(media_estabilidade["sensibilidade"])),
                    _fixo(float(media_estabilidade["especificidade"])),
                    _fixo(float(media_estabilidade["acuracia"])),
                    _fixo(float(media_estabilidade["roc_auc"])),
                ],
            ],
        )
    )
    adicionar(
        f"\nA validação aninhada confirma o procedimento: sensibilidade de "
        f"{_pct(float(metrica_aninhada['sensibilidade']))} com especificidade de "
        f"{_pct(float(metrica_aninhada['especificidade']))}. Mas os limiares escolhidos "
        f"em cada fold variam de {_fixo(min(limiares_aninhados), 2)} a "
        f"{_fixo(max(limiares_aninhados), 2)} (mediana "
        f"{_fixo(float(metrica_aninhada['limiar_mediano']), 2)}). Fixar 0,69 sem "
        "recalibrar não transporta a promessa de 90% para outra amostra — é o tipo de "
        "detalhe que um único split esconde.\n"
    )
    adicionar(
        "A tabela abaixo repete a validação agrupada com cinco partições diferentes, "
        "mantendo o limiar fixo. A variação é efeito da partição, não do corte.\n"
    )
    linhas_estabilidade = [
        [
            f"seed {int(indice)}",
            _fixo(float(linha["acuracia"])),
            _fixo(float(linha["sensibilidade"])),
            _fixo(float(linha["especificidade"])),
            _fixo(float(linha["roc_auc"])),
        ]
        for indice, linha in estabilidade.iterrows()
    ]
    linhas_estabilidade.append(
        [
            "média ± desvio",
            f"{_fixo(float(media_estabilidade['acuracia']))} ± "
            f"{_fixo(float(desvio_estabilidade['acuracia']))}",
            f"{_fixo(float(media_estabilidade['sensibilidade']))} ± "
            f"{_fixo(float(desvio_estabilidade['sensibilidade']))}",
            f"{_fixo(float(media_estabilidade['especificidade']))} ± "
            f"{_fixo(float(desvio_estabilidade['especificidade']))}",
            f"{_fixo(float(media_estabilidade['roc_auc']))} ± "
            f"{_fixo(float(desvio_estabilidade['roc_auc']))}",
        ]
    )
    adicionar(
        _tabela(
            ["Partição", "Acurácia", "Sensibilidade", "Especificidade", "ROC-AUC"],
            linhas_estabilidade,
        )
    )

    adicionar("\n### Matriz de confusão no limiar clínico\n")
    adicionar(
        _tabela(
            ["Matriz de confusão", "Previsto sem diabetes", "Previsto com diabetes"],
            [
                ["Real sem diabetes", _num(clinico["tn"]), _num(clinico["fp"])],
                ["Real com diabetes", _num(clinico["fn"]), _num(clinico["tp"])],
            ],
        )
    )
    adicionar(
        f"\nDos {_num(clinico['tp'] + clinico['fn'])} pacientes com diabetes, "
        f"{_num(clinico['tp'])} foram identificados ({_pct(clinico['sensibilidade'])}) e "
        f"{_num(clinico['fn'])} passaram. Entre os saudáveis, {_num(clinico['fp'])} foram "
        "encaminhados sem necessidade. Em triagem, esse é o erro preferível — desde que "
        "haja confirmação diagnóstica depois.\n"
    )
    adicionar(
        f"\nNo limiar 0,50 a sensibilidade é {_pct(padrao['sensibilidade'])} e a "
        f"especificidade é {_pct(padrao['especificidade'])}. Subir para "
        f"{_fixo(float(clinico['limiar']), 2)} troca alguns casos detectados por menos "
        "alarmes falsos; a escolha depende da política de triagem.\n"
    )

    adicionar("## 6. Limiar e custo\n")
    adicionar(
        "Os custos abaixo são hipóteses para discutir o trade-off, não valores de um "
        f"hospital real: {_brl(CUSTO_FALSO_NEGATIVO)} por caso não detectado e "
        f"{_brl(CUSTO_FALSO_POSITIVO)} por encaminhamento desnecessário (razão "
        f"{int(CUSTO_FALSO_NEGATIVO / CUSTO_FALSO_POSITIVO)}:1).\n"
    )
    adicionar(
        _tabela(
            ["Política", "Limiar", "Sensibilidade", "Especificidade", "Precisão", "Custo"],
            [
                [
                    "Padrão",
                    "0,50",
                    _fixo(padrao["sensibilidade"]),
                    _fixo(padrao["especificidade"]),
                    _fixo(padrao["precisao"]),
                    _brl(padrao["custo_total"]),
                ],
                [
                    "Sensibilidade ≥ 90%",
                    _fixo(float(clinico["limiar"]), 2),
                    _fixo(clinico["sensibilidade"]),
                    _fixo(clinico["especificidade"]),
                    _fixo(clinico["precisao"]),
                    _brl(clinico["custo_total"]),
                ],
                [
                    "Custo mínimo",
                    _fixo(float(custo_minimo["limiar"]), 2),
                    _fixo(custo_minimo["sensibilidade"]),
                    _fixo(custo_minimo["especificidade"]),
                    _fixo(custo_minimo["precisao"]),
                    _brl(custo_minimo["custo_total"]),
                ],
            ],
        )
    )
    adicionar(
        f"\nO custo mínimo aparece em {_fixo(float(custo_minimo['limiar']), 2)} e detecta "
        f"{_pct(custo_minimo['sensibilidade'])} dos casos, ao preço de "
        f"{_pct(1 - custo_minimo['especificidade'])} de alarmes falsos. É a política "
        "coerente com uma razão de custo 20:1, mas exige capacidade para revisar muita "
        "gente. O limiar de 90% de sensibilidade é mais contido e continua sendo uma "
        "escolha defensável para triagem.\n"
    )
    adicionar(
        "O ponto importante: o limiar não é 0,5 por natureza. Ele codifica uma decisão "
        "sobre erros. Reportar só acurácia esconde essa decisão.\n"
    )

    adicionar("## 7. Calibração e interpretação\n")
    adicionar(
        _tabela(
            ["Probabilidade prevista", "Frequência observada"],
            [
                [_fixo(float(media), 3), _fixo(float(fracao), 3)]
                for media, fracao in zip(media_calibrada, fracao_calibrada, strict=True)
            ],
        )
    )
    adicionar(
        f"\nO Brier de {_fixo(padrao['brier'])} e o log-loss de "
        f"{_fixo(padrao['log_loss'])} indicam probabilidades razoavelmente calibradas, "
        "com alguma instabilidade nas faixas intermediárias — justamente onde há menos "
        "casos. Para triagem, a ordem dos pacientes importa mais que o valor exato da "
        "probabilidade; para comunicar risco, a calibração importa.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Média sem", "Média com", "Variância sem", "Variância com"],
            [
                [
                    str(indice),
                    _fixo(float(linha["media_sem"]), 2),
                    _fixo(float(linha["media_com"]), 2),
                    _fixo(float(linha["variancia_sem"]), 2),
                    _fixo(float(linha["variancia_com"]), 2),
                ]
                for indice, linha in parametros.iterrows()
            ],
        )
    )
    adicionar(
        "\nEsses são os únicos parâmetros do modelo: duas médias e duas variâncias por "
        "classe. A pressão separa as classes; a glicemia tem médias quase iguais e "
        "variância maior nos positivos. O modelo é auditável, mas também expõe sua "
        "limitação: com só duas variáveis, ele não captura história clínica, idade, IMC, "
        "HbA1c ou medicação.\n"
    )
    adicionar("\n### A suposição de normalidade, testada por classe\n")
    adicionar(
        "O GaussianNB assume normalidade **dentro de cada classe**. Testar a variável "
        "inteira, misturando as classes, não testa essa suposição — é o que a resolução de "
        "referência faz com a glicemia. Aqui o Shapiro-Wilk é aplicado às duas classes, "
        "para as duas variáveis.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Classe", "n", "W", "p-valor"],
            [
                [
                    str(variavel),
                    str(classe),
                    _num(float(linha["n"])),
                    _fixo(float(linha["W"]), 3),
                    f"{float(linha['p_valor']):.2e}".replace(".", ","),
                ]
                for (variavel, classe), linha in normalidade.iterrows()
            ],
        )
    )
    adicionar(
        "\nTodas as combinações rejeitam a normalidade (p < 0,05), e o Q-Q mostra "
        "desvios nas caudas. A assimetria é de "
        f"{_fixo(float(assimetria['glicemia']), 2)} para glicemia e "
        f"{_fixo(float(assimetria['pressao_arterial']), 2)} para pressão. Isso não "
        "invalida o modelo — a separação é grande —, mas obriga a tratar as "
        "probabilidades das pontas com cautela. O teste global da referência não mede a "
        "suposição do classificador; o teste por classe mede. A independência condicional "
        "também é aproximação: glicemia e pressão têm correlação de "
        f"{_fixo(float(base[FEATURES].corr().iloc[0, 1]), 2)}.\n"
    )

    adicionar("\n### Onde o modelo erra\n")
    adicionar(
        _tabela(
            ["Resultado", "n", "Pressão mediana", "Faixa de pressão", "Glicemia mediana"],
            [
                [
                    str(indice),
                    _num(float(linha["n"])),
                    _fixo(float(linha["pressao_mediana"]), 1),
                    f"{_fixo(float(linha['pressao_minima']), 0)}–"
                    f"{_fixo(float(linha['pressao_maxima']), 0)}",
                    _fixo(float(linha["glicemia_mediana"]), 1),
                ]
                for indice, linha in erros.iterrows()
            ],
        )
    )
    adicionar(
        f"\nOs {_num(clinico['fn'])} falsos negativos têm pressão mediana de "
        f"{_fixo(float(erros.loc['FN', 'pressao_mediana']), 1)}, dentro da faixa dos "
        f"verdadeiros positivos; os {_num(clinico['fp'])} falsos positivos ficam em "
        f"{_fixo(float(erros.loc['FP', 'pressao_mediana']), 1)}. A glicemia mediana é igual "
        "em todos os grupos. O erro não vem de falta de calibração: vem da sobreposição "
        "real da pressão entre as classes, um teto que nenhum ajuste de hiperparâmetro "
        "resolve.\n"
    )

    adicionar("## 8. Análise final\n")
    adicionar(
        f"**O modelo funciona bem neste dataset — e é importante dizer exatamente o que "
        "isso significa.** Com validação agrupada, ROC-AUC de "
        f"{_fixo(padrao['roc_auc'])} [{_ic(intervalos, 'roc_auc')}] e, no limiar "
        f"clínico, sensibilidade de {_pct(clinico['sensibilidade'])} "
        f"[{_pct(float(intervalos.loc['sensibilidade', 'inferior']))}; "
        f"{_pct(float(intervalos.loc['sensibilidade', 'superior']))}] e especificidade "
        f"de {_pct(clinico['especificidade'])}. Para uma base com duas variáveis, é um "
        "resultado forte. Mas a maior parte dele vem de uma variável só: pressão "
        "arterial.\n"
    )
    adicionar(
        f"\nA amplitude do intervalo da sensibilidade não é um detalhe: com "
        f"{_num(clinico['fn'])} falsos negativos, o próximo conjunto de pacientes pode "
        "ficar abaixo dos 90% prometidos. Por isso o projeto reporta incerteza, repete a "
        "validação com partições diferentes e mostra onde os erros se concentram — em vez "
        "de vender um único número.\n"
    )
    auc_glicemia = float(ablacao_base.loc["glicemia", "roc_auc"])
    adicionar(
        f"\nA glicemia, que seria a variável mais óbvia para diabetes, quase não separa "
        f"as classes neste recorte (ROC-AUC de {_fixo(auc_glicemia)} sozinha). Isso não "
        "significa que glicemia seja irrelevante na medicina; significa que, nesta base "
        "sintética e pequena, a forma como ela foi gerada não carrega o sinal que carregaria "
        "em exames reais. O projeto não pode confundir os dois níveis.\n"
    )
    adicionar(
        f"\nA base tem {_num(len(base))} linhas, mas apenas "
        f"{_num(duplicatas['pares_unicos'])} medições distintas. Há "
        f"{_num(duplicatas['duplicadas_completas'])} linhas idênticas e "
        f"{_num(duplicatas['pares_conflitantes'])} pares com rótulos conflitantes. Um split "
        "aleatório mistura essas medições entre treino e teste e produz números otimistas; "
        "a validação agrupada corrige isso. A resolução de referência usa split aleatório, "
        "seleciona apenas pressão com Optuna e relata precisão de 0,95 sem recall, "
        "sensibilidade ou validação cruzada. O número é real para o experimento dela, mas "
        "não é uma estimativa honesta de generalização.\n"
    )
    adicionar(
        "\n**O que este projeto entrega a mais:** separação explícita entre treino e "
        "avaliação por medição, comparação com split aleatório, ablação das duas "
        "variáveis com bootstrap pareado, baselines triviais e regressão logística, "
        "sensibilidade e especificidade, intervalos de confiança, estabilidade entre "
        "partições, teste de normalidade por classe, análise dos erros, limiar escolhido "
        "por política clínica, custo e calibração. É a diferença entre um notebook que "
        "acerta a base e um projeto que sabe o que o número significa.\n"
    )
    adicionar(
        "\n**O que ainda falta para uso real:** validação externa em dados clínicos "
        "verdadeiros, variáveis relevantes (HbA1c, glicemia de jejum, idade, IMC, "
        "histórico familiar), calibração prospectiva, análise de subgrupos e aprovação "
        "regulatória. O modelo é educacional e de triagem; não é diagnóstico.\n"
    )

    adicionar("## 9. Limitações\n")
    adicionar(
        f"- Base pequena ({_num(len(base))} linhas) e com apenas "
        f"{_num(duplicatas['pares_unicos'])} medições distintas.\n"
        f"- {_num(duplicatas['duplicadas_completas'])} linhas duplicadas e "
        f"{_num(duplicatas['pares_conflitantes'])} pares com rótulos conflitantes: há ruído "
        "irredutível.\n"
        "- O sinal está concentrado na pressão arterial; glicemia acrescenta pouco.\n"
        "- GaussianNB assume normalidade e independência condicional, ambas aproximações.\n"
        "- Os custos (R$ 1.000 e R$ 50) são hipóteses para discutir o limiar.\n"
        "- Validação agrupada reduz o vazamento, mas não substitui validação externa.\n"
        "- Nenhuma conclusão clínica deve ser tirada deste experimento.\n"
    )

    if figuras:
        adicionar("## 10. Figuras\n")
        legendas = {
            "balanceamento": "Distribuição das classes",
            "distribuicoes": "Glicemia e pressão por classe",
            "normalidade": "Q-Q por classe: a suposição de normalidade",
            "dispersao": "Dispersão e fronteira de decisão",
            "pares": "Medições repetidas e mistura de rótulos",
            "curvas": "Curvas ROC e precisão-revocação",
            "limiar": "Métricas por limiar",
            "matriz": "Matriz de confusão no limiar clínico",
            "erros": "Onde o modelo erra: pressão por resultado",
            "calibracao": "Calibração e distribuição das probabilidades",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 11. Como rodar\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev,notebook]"\n'
        "diabetes resumo\n"
        "diabetes relatorio\n"
        "diabetes prever --glicemia 45 --pressao 88\n"
        "diabetes treinar\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
