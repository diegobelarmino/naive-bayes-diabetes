# Classificação de diabetes com Naive Bayes

[![CI](https://github.com/diegobelarmino/naive-bayes-diabetes/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/naive-bayes-diabetes/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange.svg)](https://scikit-learn.org/)

Desafio da jornada de Machine Learning da
[Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-naive-bayes-1):
prever diabetes a partir de **glicemia** e **pressão arterial** com Gaussian
Naive Bayes.

O diferencial não é o algoritmo — é a avaliação. A base repete a mesma medição
em várias linhas, então um split aleatório vaza informação. Aqui a validação é
agrupada por medição, o limiar é escolhido por sensibilidade e o resultado é
discutido pelo que ele realmente prova.

## Resultado

| Métrica | Valor |
| --- | --- |
| Registros | 995 (150 medições distintas) |
| Prevalência de diabetes | 50,05% |
| Modelo | GaussianNB com glicemia e pressão |
| Validação | 5 folds agrupados pela medição (out-of-fold) |
| ROC-AUC | **0,981** |
| PR-AUC | 0,983 |
| Sensibilidade / especificidade (limiar 0,50) | 93,6% / 93,2% |
| Limiar clínico (sensibilidade ≥ 90%) | **0,69** |
| Sensibilidade / especificidade (clínico) | **90,6% / 96,4%** |
| Precisão (clínico) | 96,2% |
| Acurácia (clínico) | 93,5% |
| Brier | 0,050 |

## O achado que muda a leitura

**O sinal está quase todo na pressão arterial.**

| Features | Acurácia | Sensibilidade | Especificidade | ROC-AUC |
| --- | --- | --- | --- | --- |
| glicemia | 0,676 | 0,544 | 0,809 | 0,706 |
| pressão arterial | 0,907 | 0,910 | 0,903 | 0,971 |
| glicemia + pressão | **0,934** | **0,936** | **0,932** | **0,981** |

A glicemia, que seria a variável mais óbvia para diabetes, quase não separa as
classes neste recorte. Isso não significa que ela seja irrelevante na medicina;
significa que esta base sintética não carrega o sinal que um exame real
carregaria.

## O problema escondido: 995 linhas, 150 medições

- 845 linhas repetem uma medição já existente.
- 820 linhas são idênticas, incluindo o alvo.
- 25 pares de `(glicemia, pressão)` aparecem com **os dois rótulos** — 410 linhas
  em conflito direto.

Um split aleatório coloca a mesma medição em treino e teste, e o modelo decora.
Com apenas pressão arterial, o split aleatório sobe a precisão para **0,946** —
perto dos 0,95 relatados na resolução de referência. Com validação agrupada, cai
para **0,904**. Parte daquele número é vazamento.

A validação deste projeto usa `StratifiedGroupKFold`, mantendo todas as linhas
de uma medição na mesma dobra. É a diferença entre medir generalização e medir
memorização.

## O que a resolução de referência faz e este projeto acrescenta

| Item | Referência | Este projeto |
| --- | --- | --- |
| Modelo | GaussianNB | GaussianNB |
| Features | Optuna seleciona apenas pressão | ablação das duas variáveis + modelo final com ambas |
| Split | aleatório 80/20 | agrupado por medição + comparação com aleatório |
| Métricas | precisão | sensibilidade, especificidade, F1, ROC-AUC, PR-AUC, Brier |
| Limiar | 0,5 fixo | 0,5, clínico (sens ≥ 90%) e custo mínimo |
| Duplicatas | não trata | quantifica, agrupa e mostra o efeito |
| Calibração | não avalia | curva de calibração + Brier/log-loss |
| Análise final | descritiva | crítica, com o que o dataset permite e não permite concluir |

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,notebook]"

diabetes resumo
diabetes relatorio
diabetes prever --glicemia 45 --pressao 88
diabetes treinar
pytest
```

O comando `diabetes prever` usa o limiar clínico de 90% de sensibilidade, não o
0,5. A saída inclui o aviso de que o modelo é educacional.

## Notebook

`notebooks/desafio.ipynb` — 18 células, executado de ponta a ponta. A CI executa
o notebook inteiro a cada push.

## Estrutura

```text
src/naive_bayes_diabetes/
  dados.py        leitura, normalização, validação e chave de grupo
  perfil.py       balanceamento, distribuições, correlações e faixas
  features.py     matriz X/y e subconjuntos da ablação
  avaliacao.py    sensibilidade, especificidade, limiar e custo
  modelo.py       GaussianNB, validação agrupada, ablação e treino final
  graficos.py     8 figuras
  relatorio.py    reports/relatorio.md (com a análise final)
  persistencia.py modelo.joblib + model_card.json
  cli.py          diabetes resumo | relatorio | prever | treinar
tests/            71 testes
notebooks/        desafio.ipynb executado
reports/          relatório e figuras
data/             dataset oficial versionado
```

## Decisões de método

- **Validação agrupada pela medição** — a única avaliação honesta para esta base.
- **Sensibilidade e especificidade** — acurácia sozinha não responde à pergunta
  clínica.
- **Limiar por política**, não por hábito: 90% de sensibilidade, maximizando a
  especificidade. O custo mínimo também é mostrado, com custos explícitos.
- **Ablação** para medir a contribuição real de cada variável.
- **Calibração** para saber se a probabilidade pode ser lida como risco.
- **Sem padronização** — GaussianNB estima média e variância; escala não altera a
  decisão.

## Limitações

- Base pequena, sintética e com apenas 150 medições distintas.
- 820 linhas duplicadas e 25 pares com rótulos conflitantes: há ruído irredutível.
- O sinal está concentrado na pressão; glicemia acrescenta pouco.
- GaussianNB assume normalidade e independência condicional, ambas aproximações.
- Os custos (R$ 1.000 e R$ 50) são hipóteses para discutir o limiar.
- Validação agrupada reduz o vazamento, mas não substitui validação externa.
- **Não é dispositivo médico.** Não substitui exame clínico, laudo ou decisão
  profissional.

## Licença

MIT
