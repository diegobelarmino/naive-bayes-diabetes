import pytest

from naive_bayes_diabetes.perfil import (
    balanceamento,
    correlacoes,
    descritivas_por_classe,
    pares_frequentes,
    taxa_por_faixa,
)
from naive_bayes_diabetes.perfil import teste_normalidade as normalidade_por_classe


class TestBalanceamento:
    def test_soma_e_proporcao(self, base):
        tabela = balanceamento(base)

        assert tabela["pacientes"].sum() == len(base)
        assert tabela["proporcao"].sum() == pytest.approx(1.0)
        assert list(tabela["classe"]) == [0, 1]

    def test_classes_quase_iguais(self, base):
        tabela = balanceamento(base).set_index("classe")

        assert tabela.loc[0, "pacientes"] == 497
        assert tabela.loc[1, "pacientes"] == 498


class TestDescritivas:
    def test_variaveis(self, base):
        tabela = descritivas_por_classe(base)

        assert list(tabela.index) == ["glicemia", "pressao_arterial"]
        assert {"media_sem", "media_com", "desvio_sem", "desvio_com"} <= set(tabela.columns)

    def test_pressao_separa_e_glicemia_nao(self, base):
        tabela = descritivas_por_classe(base)

        assert (
            tabela.loc["pressao_arterial", "media_sem"]
            > tabela.loc["pressao_arterial", "media_com"]
        )
        assert abs(tabela.loc["glicemia", "diferenca_relativa"]) < 0.05
        assert tabela.loc["pressao_arterial", "diferenca_relativa"] < -0.1


class TestCorrelacoes:
    def test_ordenada_por_absoluto(self, base):
        serie = correlacoes(base)

        assert list(serie.index) == ["pressao_arterial", "glicemia"]
        assert serie.abs().is_monotonic_decreasing

    def test_pressao_domina(self, base):
        serie = correlacoes(base)

        assert serie["pressao_arterial"] < -0.7
        assert abs(serie["glicemia"]) < 0.1


class TestTaxaPorFaixa:
    def test_cobre_todos_os_pacientes(self, base):
        tabela = taxa_por_faixa(base, "pressao_arterial", largura=5)

        assert tabela["pacientes"].sum() == len(base)
        assert tabela["casos"].sum() == int(base["diabetes"].sum())
        assert tabela["centro"].is_monotonic_increasing
        assert tabela["taxa"].between(0, 1).all()

    def test_faixas_de_glicemia(self, base):
        tabela = taxa_por_faixa(base, "glicemia", largura=5)

        assert len(tabela) > 3
        assert tabela["pacientes"].max() > 0

    def test_largura_invalida(self, base):
        with pytest.raises(ValueError):
            taxa_por_faixa(base, "glicemia", largura=0)


class TestParesFrequentes:
    def test_limite_e_ordenacao(self, base):
        tabela = pares_frequentes(base, n=5)

        assert len(tabela) == 5
        assert tabela["linhas"].is_monotonic_decreasing
        assert tabela["taxa"].between(0, 1).all()


class TestNormalidade:
    def test_quatro_combinacoes(self, base):
        tabela = normalidade_por_classe(base)

        assert len(tabela) == 4
        assert list(tabela.index.names) == ["variavel", "classe"]
        assert tabela["n"].sum() == len(base) * 2

    def test_rejeita_normalidade_em_todas(self, base):
        tabela = normalidade_por_classe(base)

        assert tabela["p_valor"].between(0, 1).all()
        assert (tabela["p_valor"] < 0.05).all()
        assert (tabela["W"] > 0).all()
