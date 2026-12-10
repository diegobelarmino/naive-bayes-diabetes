import numpy as np
import pytest

from naive_bayes_diabetes.avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    limiar_para_sensibilidade,
    matriz,
    melhor_limiar_por_custo,
    metricas,
    metricas_de_predicao,
    tabela_limiares,
)


class TestMatriz:
    def test_soma_as_linhas(self, base, probabilidade):
        cm = matriz(base["diabetes"], probabilidade, 0.5)

        assert cm.shape == (2, 2)
        assert cm.sum() == len(base)

    def test_limiar_extremo(self, base, probabilidade):
        cm = matriz(base["diabetes"], probabilidade, 1.1)

        assert cm[0, 1] == 0
        assert cm[1, 1] == 0


class TestMetricas:
    def test_coerencia(self, base, probabilidade):
        avaliacao = metricas(base["diabetes"], probabilidade, 0.5)

        assert avaliacao["tn"] + avaliacao["fp"] + avaliacao["fn"] + avaliacao["tp"] == len(base)
        assert avaliacao["sensibilidade"] == pytest.approx(
            avaliacao["tp"] / (avaliacao["tp"] + avaliacao["fn"])
        )
        assert avaliacao["especificidade"] == pytest.approx(
            avaliacao["tn"] / (avaliacao["tn"] + avaliacao["fp"])
        )
        assert avaliacao["custo_total"] == pytest.approx(
            avaliacao["fn"] * CUSTO_FALSO_NEGATIVO + avaliacao["fp"] * CUSTO_FALSO_POSITIVO
        )

    def test_classificador_perfeito(self):
        avaliacao = metricas([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)

        assert avaliacao["sensibilidade"] == 1.0
        assert avaliacao["especificidade"] == 1.0
        assert avaliacao["precisao"] == 1.0
        assert avaliacao["acuracia"] == 1.0
        assert avaliacao["roc_auc"] == 1.0

    def test_auc_independe_do_limiar(self, base, probabilidade):
        baixo = metricas(base["diabetes"], probabilidade, 0.2)
        alto = metricas(base["diabetes"], probabilidade, 0.8)

        assert baixo["roc_auc"] == pytest.approx(alto["roc_auc"])
        assert baixo["brier"] == pytest.approx(alto["brier"])

    def test_metricas_de_probabilidade(self, base, probabilidade):
        avaliacao = metricas(base["diabetes"], probabilidade, 0.5)

        assert 0 <= avaliacao["brier"] <= 1
        assert avaliacao["log_loss"] > 0
        assert 0.9 < avaliacao["roc_auc"] <= 1

    def test_metricas_de_predicao_equivalentes(self, base, probabilidade):
        limiar = 0.69
        previsto = (probabilidade >= limiar).astype(int)
        direta = metricas_de_predicao(base["diabetes"], previsto, probabilidade)
        por_limiar = metricas(base["diabetes"], probabilidade, limiar)

        for chave in ("tn", "fp", "fn", "tp", "sensibilidade", "especificidade", "acuracia"):
            assert direta[chave] == pytest.approx(por_limiar[chave])


class TestTabelaLimiares:
    def test_limites_da_tabela(self, base, probabilidade):
        tabela = tabela_limiares(base["diabetes"], probabilidade)

        assert tabela["limiar"].min() == 0.0
        assert tabela["limiar"].max() == 1.0

    def test_monotonicidade(self, base, probabilidade):
        tabela = tabela_limiares(base["diabetes"], probabilidade).sort_values("limiar")

        assert tabela["sensibilidade"].is_monotonic_decreasing
        assert tabela["especificidade"].is_monotonic_increasing

    def test_custo_calculado(self, base, probabilidade):
        tabela = tabela_limiares(base["diabetes"], probabilidade)

        esperado = tabela["fn"] * CUSTO_FALSO_NEGATIVO + tabela["fp"] * CUSTO_FALSO_POSITIVO
        assert np.allclose(tabela["custo_total"], esperado)


class TestLimiarPorSensibilidade:
    def test_atinge_o_alvo(self, base, probabilidade):
        escolhido = limiar_para_sensibilidade(base["diabetes"], probabilidade, 0.90)

        assert escolhido["sensibilidade"] >= 0.90
        assert escolhido["especificidade"] > 0.90
        assert 0.5 < escolhido["limiar"] < 1

    def test_alvo_menor_sobe_o_limiar(self, base, probabilidade):
        exigente = limiar_para_sensibilidade(base["diabetes"], probabilidade, 0.95)
        flexivel = limiar_para_sensibilidade(base["diabetes"], probabilidade, 0.85)

        assert flexivel["limiar"] >= exigente["limiar"]

    def test_alvo_invalido(self, base, probabilidade):
        with pytest.raises(ValueError):
            limiar_para_sensibilidade(base["diabetes"], probabilidade, 1.5)


class TestLimiarPorCusto:
    def test_custo_minimo_e_menor(self, base, probabilidade):
        tabela = tabela_limiares(base["diabetes"], probabilidade)
        escolhido = melhor_limiar_por_custo(base["diabetes"], probabilidade)

        assert escolhido["custo_total"] == pytest.approx(tabela["custo_total"].min())

    def test_custos_negativos(self, base, probabilidade):
        with pytest.raises(ValueError):
            melhor_limiar_por_custo(base["diabetes"], probabilidade, custo_falso_negativo=-1)

    def test_falso_negativo_caro_baixa_o_limiar(self, base, probabilidade):
        barato = melhor_limiar_por_custo(
            base["diabetes"],
            probabilidade,
            custo_falso_negativo=100,
            custo_falso_positivo=100,
        )
        caro = melhor_limiar_por_custo(
            base["diabetes"],
            probabilidade,
            custo_falso_negativo=10_000,
            custo_falso_positivo=10,
        )

        assert caro["limiar"] <= barato["limiar"]
