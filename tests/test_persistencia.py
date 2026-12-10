import numpy as np
import pytest

from naive_bayes_diabetes.avaliacao import metricas
from naive_bayes_diabetes.dados import FEATURES
from naive_bayes_diabetes.modelo import probabilidades_oof, treinar_final
from naive_bayes_diabetes.persistencia import carregar_modelo, salvar_modelo


class TestPersistencia:
    def test_roundtrip(self, tmp_path, base):
        modelo = treinar_final(base)
        probabilidade = probabilidades_oof(base, por_grupo=True)
        avaliacao = metricas(base["diabetes"], probabilidade, 0.69)

        caminho_modelo, caminho_card = salvar_modelo(modelo, 0.69, avaliacao, base, tmp_path)
        carregado, card = carregar_modelo(tmp_path)

        assert caminho_modelo.exists()
        assert caminho_card.exists()
        assert card["algoritmo"] == "GaussianNB"
        assert card["limiar"] == pytest.approx(0.69)
        assert card["metricas_out_of_fold"]["tn"] == avaliacao["tn"]
        assert np.allclose(
            carregado.predict_proba(base[FEATURES].head(5)),
            modelo.predict_proba(base[FEATURES].head(5)),
        )

    def test_card_tem_parametros(self, tmp_path, base):
        modelo = treinar_final(base)
        avaliacao = metricas(base["diabetes"], probabilidades_oof(base), 0.5)
        salvar_modelo(modelo, 0.5, avaliacao, base, tmp_path)

        _, card = carregar_modelo(tmp_path)

        assert set(card["parametros"]) == set(FEATURES)
        assert card["dataset"]["pares_unicos"] == 150
        assert "dispositivo médico" in card["aviso"]

    def test_arquivo_ausente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            carregar_modelo(tmp_path)
