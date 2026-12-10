import numpy as np
import pytest

from naive_bayes_diabetes.estatistica import bootstrap_diferenca, bootstrap_intervalos
from naive_bayes_diabetes.modelo import probabilidades_oof


class TestBootstrapIntervalos:
    def test_formato_e_ordem(self, base, probabilidade):
        intervalos = bootstrap_intervalos(base, probabilidade, 0.69, n_boot=120, semente=7)

        assert list(intervalos.index) == [
            "roc_auc",
            "acuracia",
            "sensibilidade",
            "especificidade",
            "precisao",
            "brier",
        ]
        assert (intervalos["inferior"] <= intervalos["superior"]).all()
        assert intervalos[["inferior", "superior"]].stack().between(0, 1).all()

    def test_reprodutivel(self, base, probabilidade):
        primeira = bootstrap_intervalos(base, probabilidade, 0.5, n_boot=100, semente=3)
        segunda = bootstrap_intervalos(base, probabilidade, 0.5, n_boot=100, semente=3)

        assert primeira.equals(segunda)

    def test_poucas_reamostragens(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_intervalos(base, probabilidade, n_boot=10)

    def test_confianca_invalida(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_intervalos(base, probabilidade, n_boot=100, confianca=1.5)


class TestBootstrapDiferenca:
    def test_auc_positiva(self, base, probabilidade):
        pressao = probabilidades_oof(base, ["pressao_arterial"], por_grupo=True)
        resultado = bootstrap_diferenca(
            base, probabilidade, pressao, metrica="roc_auc", n_boot=200, semente=5
        )

        assert resultado["diferenca"] > 0
        assert resultado["inferior"] > 0
        assert resultado["superior"] < 0.05
        assert 0 <= resultado["p_valor"] <= 1

    def test_troca_de_lado(self, base, probabilidade):
        pressao = probabilidades_oof(base, ["pressao_arterial"], por_grupo=True)
        ida = bootstrap_diferenca(
            base, probabilidade, pressao, metrica="acuracia", n_boot=100, semente=5
        )
        volta = bootstrap_diferenca(
            base, pressao, probabilidade, metrica="acuracia", n_boot=100, semente=5
        )

        assert ida["diferenca"] == pytest.approx(-volta["diferenca"])
        assert np.sign(ida["inferior"]) == -np.sign(volta["superior"])

    def test_metrica_invalida(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_diferenca(base, probabilidade, probabilidade, metrica="rmse")

    def test_poucas_reamostragens(self, base, probabilidade):
        with pytest.raises(ValueError):
            bootstrap_diferenca(base, probabilidade, probabilidade, n_boot=10)
