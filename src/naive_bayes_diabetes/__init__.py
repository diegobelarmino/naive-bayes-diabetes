"""Classificação de diabetes com Gaussian Naive Bayes e validação agrupada."""

from .avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    limiar_para_sensibilidade,
    matriz,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import (
    ALVO,
    COLUNAS,
    FEATURES,
    carregar,
    chave_de_grupo,
    pares_de_medicao,
    resumo_duplicatas,
    taxa_de_diabetes,
    validar,
)
from .estatistica import bootstrap_diferenca, bootstrap_intervalos
from .features import matriz as matriz_de_features
from .features import subconjuntos
from .modelo import (
    ablacao,
    comparar_modelos,
    comparar_splits,
    criar_modelo,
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
    taxa_por_faixa,
    teste_normalidade,
)
from .persistencia import carregar_modelo, salvar_modelo
from .relatorio import gerar_relatorio

__version__ = "0.1.0"

__all__ = [
    "ALVO",
    "COLUNAS",
    "CUSTO_FALSO_NEGATIVO",
    "CUSTO_FALSO_POSITIVO",
    "FEATURES",
    "ablacao",
    "balanceamento",
    "bootstrap_diferenca",
    "bootstrap_intervalos",
    "carregar",
    "carregar_modelo",
    "chave_de_grupo",
    "comparar_modelos",
    "comparar_splits",
    "correlacoes",
    "criar_modelo",
    "descritivas_por_classe",
    "erros_por_resultado",
    "gerar_relatorio",
    "limiar_para_sensibilidade",
    "matriz",
    "matriz_de_features",
    "melhor_limiar_por_custo",
    "metricas",
    "pares_de_medicao",
    "pares_frequentes",
    "parametros_por_classe",
    "probabilidades_oof",
    "resumo_duplicatas",
    "salvar_modelo",
    "subconjuntos",
    "tabela_limiares",
    "taxa_de_diabetes",
    "taxa_por_faixa",
    "teste_normalidade",
    "treinar_final",
    "validacao_aninhada",
    "validacao_repetida",
    "validar",
]
