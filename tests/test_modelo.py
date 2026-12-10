import numpy as np
from sklearn.naive_bayes import GaussianNB

from naive_bayes_diabetes.dados import FEATURES
from naive_bayes_diabetes.modelo import (
    ablacao,
    comparar_splits,
    criar_modelo,
    parametros_por_classe,
    probabilidades_oof,
    treinar_final,
)


class TestProbabilidadesOOF:
    def test_tamanho_e_faixa(self, base, probabilidade):
        assert len(probabilidade) == len(base)
        assert probabilidade.between(0, 1).all()

    def test_reprodutivel(self, base):
        primeira = probabilidades_oof(base, por_grupo=True)
        segunda = probabilidades_oof(base, por_grupo=True)

        assert np.array_equal(primeira, segunda)

    def test_grupo_nao_vaza(self, base, probabilidade):
        tabela = base[FEATURES].assign(probabilidade=probabilidade.to_numpy())
        dispersao = tabela.groupby(FEATURES)["probabilidade"].nunique()

        assert dispersao.max() == 1

    def test_split_aleatorio_difere(self, base):
        agrupado = probabilidades_oof(base, por_grupo=True)
        aleatorio = probabilidades_oof(base, por_grupo=False)

        assert not np.array_equal(agrupado, aleatorio)


class TestCompararSplits:
    def test_formato(self, base):
        tabela = comparar_splits(base)

        assert list(tabela.index) == ["aleatório", "agrupado por medição"]
        assert {"acuracia", "sensibilidade", "especificidade", "precisao"} <= set(tabela.columns)

    def test_valores_plausiveis(self, base):
        tabela = comparar_splits(base)

        assert tabela["roc_auc"].min() > 0.9
        assert tabela["acuracia"].between(0, 1).all()


class TestAblacao:
    def test_formato(self, base):
        tabela = ablacao(base)

        assert list(tabela.index) == ["glicemia", "pressão arterial", "glicemia + pressão"]
        assert "roc_auc" in tabela.columns

    def test_pressao_domina(self, base):
        tabela = ablacao(base)

        assert tabela.loc["pressão arterial", "roc_auc"] > tabela.loc["glicemia", "roc_auc"]
        assert (
            tabela.loc["glicemia + pressão", "roc_auc"] >= tabela.loc["pressão arterial", "roc_auc"]
        )

    def test_glicemia_sozinha_e_fraca(self, base):
        tabela = ablacao(base)

        assert tabela.loc["glicemia", "roc_auc"] < 0.8


class TestTreinoFinal:
    def test_modelo_treinado(self, base):
        modelo = treinar_final(base)

        assert isinstance(modelo, GaussianNB)
        assert modelo.n_features_in_ == 2
        assert list(modelo.classes_) == [0, 1]

    def test_probabilidades(self, base):
        modelo = treinar_final(base)
        probabilidade = modelo.predict_proba(base[FEATURES].head(10))[:, 1]

        assert len(probabilidade) == 10
        assert ((probabilidade >= 0) & (probabilidade <= 1)).all()

    def test_criar_modelo(self):
        assert isinstance(criar_modelo(), GaussianNB)


class TestParametros:
    def test_formato(self, base):
        tabela = parametros_por_classe(treinar_final(base))

        assert list(tabela.index) == FEATURES
        assert {"media_sem", "media_com", "variancia_sem", "variancia_com"} <= set(tabela.columns)
        assert (tabela[["variancia_sem", "variancia_com"]] > 0).all().all()

    def test_pressao_separa(self, base):
        tabela = parametros_por_classe(treinar_final(base))

        assert (
            tabela.loc["pressao_arterial", "media_sem"]
            > tabela.loc["pressao_arterial", "media_com"]
        )
        assert abs(tabela.loc["glicemia", "media_sem"] - tabela.loc["glicemia", "media_com"]) < 1

    def test_subconjunto(self, base):
        tabela = parametros_por_classe(treinar_final(base, ["glicemia"]), ["glicemia"])

        assert list(tabela.index) == ["glicemia"]
