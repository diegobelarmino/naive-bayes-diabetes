import json

import pytest

from naive_bayes_diabetes.cli import main
from naive_bayes_diabetes.relatorio import gerar_relatorio


@pytest.fixture(scope="session")
def relatorio(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("relatorio")
    destino = gerar_relatorio(pasta / "relatorio.md", pasta / "figuras", n_boot=150)
    return destino, destino.read_text(encoding="utf-8")


def test_relatorio_tem_as_secoes(relatorio):
    _, texto = relatorio
    for secao in (
        "Resumo",
        "1. Origem dos dados",
        "2. Análise exploratória",
        "3. Metodologia",
        "4. Split aleatório vs. agrupado",
        "Comparação com alternativas",
        "5. Avaliação",
        "Incerteza e estabilidade",
        "A escolha do limiar também precisa ser validada",
        "6. Limiar e custo",
        "7. Calibração e interpretação",
        "A suposição de normalidade",
        "Onde o modelo erra",
        "8. Análise final",
        "9. Limitações",
        "11. Como rodar",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_usa_o_dataset_oficial(relatorio):
    _, texto = relatorio

    assert "995" in texto
    assert "150" in texto
    assert "rocketseat-education" in texto


def test_relatorio_discute_repeticoes_e_vazamento(relatorio):
    _, texto = relatorio

    assert "medições repetidas" in texto
    assert "vazamento" in texto
    assert "StratifiedGroupKFold" in texto
    assert "rótulos conflitantes" in texto


def test_relatorio_quantifica_incerteza(relatorio):
    _, texto = relatorio

    assert "bootstrap agrupado" in texto
    assert "IC 95%" in texto
    assert "validação aninhada" in texto
    assert "limiar fixo" in texto.lower()


def test_relatorio_tem_limiar_e_custo(relatorio):
    _, texto = relatorio

    assert "Sensibilidade ≥ 90%" in texto
    assert "Custo mínimo" in texto
    assert "R$" in texto


def test_relatorio_gera_dez_figuras(relatorio):
    destino, _ = relatorio
    pngs = {p.name for p in (destino.parent / "figuras").glob("*.png")}

    assert pngs == {
        "balanceamento.png",
        "calibracao.png",
        "curvas.png",
        "dispersao.png",
        "distribuicoes.png",
        "erros.png",
        "limiar.png",
        "matriz_confusao.png",
        "normalidade.png",
        "pares_repetidos.png",
    }
    assert (destino.parent / "figuras" / "curvas.png").stat().st_size > 0


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md", n_boot=100)

    assert not (tmp_path / "figuras").exists()


class TestCLI:
    def test_resumo(self, capsys):
        codigo = main(["resumo"])
        saida = capsys.readouterr().out

        assert codigo == 0
        assert "registros" in saida
        assert "ROC-AUC" in saida
        assert "limiar clínico" in saida
        assert "aninhada" in saida

    def test_prever_baixo_risco(self, capsys):
        codigo = main(["prever", "--glicemia", "45", "--pressao", "88"])
        saida = capsys.readouterr().out

        assert codigo == 0
        assert "probabilidade de diabetes" in saida
        assert "sem indicação" in saida
        assert "não substitui" in saida

    def test_prever_alto_risco(self, capsys):
        codigo = main(["prever", "--glicemia", "45", "--pressao", "55"])
        saida = capsys.readouterr().out

        assert codigo == 0
        assert "COM INDICAÇÃO" in saida

    def test_prever_fora_da_faixa(self, capsys):
        codigo = main(["prever", "--glicemia", "45", "--pressao", "1000"])

        assert codigo == 2
        assert "fora da faixa" in capsys.readouterr().err

    def test_treinar_salva_modelo_e_card(self, tmp_path, capsys):
        codigo = main(["treinar", "--saida", str(tmp_path)])
        saida = capsys.readouterr().out

        assert codigo == 0
        assert (tmp_path / "modelo.joblib").exists()
        assert (tmp_path / "model_card.json").exists()
        assert "model card" in saida

        card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
        assert card["algoritmo"] == "GaussianNB"
        assert 0 < card["limiar"] < 1
        assert card["sensibilidade_alvo"] == pytest.approx(0.90)
        assert card["dataset"]["pares_unicos"] == 150
        assert card["validacao"]["esquema"] == "StratifiedGroupKFold"
        assert card["limitacoes"]
