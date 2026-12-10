import pandas as pd
import pytest

from naive_bayes_diabetes.dados import (
    ALVO,
    COLUNAS,
    ErroDeDados,
    carregar,
    chave_de_grupo,
    pares_de_medicao,
    resumo_duplicatas,
    taxa_de_diabetes,
    validar,
)


class TestCarregar:
    def test_formato(self, base):
        assert base.shape == (995, 3)
        assert list(base.columns) == COLUNAS

    def test_tipos_numericos(self, base):
        assert all(pd.api.types.is_numeric_dtype(base[coluna]) for coluna in COLUNAS)

    def test_sem_nulos(self, base):
        assert not base.isna().any().any()

    def test_balanceamento(self, base):
        assert base[ALVO].value_counts().to_dict() == {0: 497, 1: 498}

    def test_taxa(self, base):
        assert taxa_de_diabetes(base) == pytest.approx(0.5005, abs=0.0001)

    def test_normaliza_nomes_com_acento_e_espaco(self, tmp_path, base):
        caminho = tmp_path / "variante.csv"
        variante = base.rename(
            columns={
                "glicemia": "Glicemia",
                "pressao_arterial": "Pressão Arterial",
                "diabetes": "Diabetes",
            }
        )
        variante.to_csv(caminho, index=False)

        lida = carregar(caminho)
        assert list(lida.columns) == COLUNAS
        assert len(lida) == len(base)

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"glicemia": [45], "diabetes": [0]}).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_valor_nao_numerico(self, tmp_path, base):
        caminho = tmp_path / "texto.csv"
        copia = base.head(120).copy()
        copia["glicemia"] = copia["glicemia"].astype(object)
        copia.loc[copia.index[0], "glicemia"] = "alto"
        copia.to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="não numéricos"):
            carregar(caminho)

    def test_nulo(self, tmp_path, base):
        caminho = tmp_path / "nulo.csv"
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "pressao_arterial"] = None
        copia.to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="nulos"):
            carregar(caminho)


class TestValidar:
    def test_base_valida_passa(self, base):
        validar(base)

    def test_alvo_invalido(self, base):
        copia = base.copy()
        copia.loc[copia.index[0], ALVO] = 2

        with pytest.raises(ErroDeDados, match="0 ou 1"):
            validar(copia)

    def test_glicemia_fora_da_faixa(self, base):
        copia = base.copy()
        copia.loc[copia.index[0], "glicemia"] = 5

        with pytest.raises(ErroDeDados, match="glicemia fora"):
            validar(copia)

    def test_pressao_fora_da_faixa(self, base):
        copia = base.copy()
        copia.loc[copia.index[0], "pressao_arterial"] = 400

        with pytest.raises(ErroDeDados, match="pressao_arterial fora"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(50))


class TestRepeticoes:
    def test_resumo_exato(self, base):
        resumo = resumo_duplicatas(base)

        assert resumo == {
            "linhas": 995,
            "pares_unicos": 150,
            "linhas_repetidas": 845,
            "duplicadas_completas": 820,
            "pares_conflitantes": 25,
            "linhas_conflitantes": 410,
        }

    def test_chave_de_grupo(self, base):
        grupos = chave_de_grupo(base)

        assert len(grupos) == len(base)
        assert grupos.nunique() == 150
        assert grupos.iloc[0] == "40_85"

    def test_pares_de_medicao(self, base):
        tabela = pares_de_medicao(base)

        assert len(tabela) == 150
        assert list(tabela.columns) == ["glicemia", "pressao_arterial", "linhas", "taxa", "rotulos"]
        assert tabela["linhas"].is_monotonic_decreasing
        assert tabela["linhas"].sum() == len(base)
