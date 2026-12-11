# Classificação de diabetes com Naive Bayes

[![CI](https://github.com/diegobelarmino/naive-bayes-diabetes/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/naive-bayes-diabetes/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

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
| ROC-AUC | **0,981** [0,967; 0,989] |
| PR-AUC | 0,983 |
| Sensibilidade / especificidade (limiar 0,50) | 93,6% / 93,2% |
| Limiar clínico (sensibilidade ≥ 90%) | **0,69** |
| Sensibilidade / especificidade (clínico) | **90,6% / 96,4%** |
| Sensibilidade no bootstrap (IC 95%) | 84,7%–95,1% |
| Validação aninhada (limiar por fold) | sens. 90,8% / esp. 95,6% |
| Precisão (clínico) | 96,2% |
| Acurácia (clínico) | 93,5% |
| Brier | 0,050 |

## O achado que muda a leitura

**O sinal está quase todo na pressão arterial.**

| Features | Acurácia | Sensibilidade | Especificidade | Precisão | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| glicemia | 0,676 | 0,544 | 0,809 | 0,740 | 0,706 |
| pressão arterial | 0,907 | 0,910 | 0,903 | 0,904 | 0,971 |
| glicemia + pressão | **0,934** | **0,936** | **0,932** | **0,932** | **0,981** |
| regressão logística | 0,931 | 0,918 | 0,944 | 0,942 | 0,975 |
| sempre negativo | 0,499 | 0,000 | 1,000 | 0,000 | 0,500 |
| sempre positivo | 0,501 | 1,000 | 0,000 | 0,501 | 0,500 |

A glicemia, que seria a variável mais óbvia para diabetes, quase não separa as
classes neste recorte. Isso não significa que ela seja irrelevante na medicina;
significa que esta base sintética não carrega o sinal que um exame real
carregaria.

O bootstrap agrupado separa dois efeitos: em **ordenação**, a glicemia acrescenta
(ΔAUC +0,010 [0,003; 0,019], p ≈ 0,002); em **acurácia no limiar 0,50**, o ganho
de 2,7 p.p. tem intervalo que tangencia zero (p ≈ 0,058) e não é conclusivo. Como
a seleção foi por ROC-AUC, manter as duas variáveis é defensável — mas a
justificativa precisa ser essa, não “as duas são importantes”.

A regressão logística com as mesmas duas variáveis fica em AUC 0,975, abaixo do
GaussianNB; um modelo mais flexível não se paga com 150 medições. As políticas
triviais fecham o argumento: “sempre negativo” tem especificidade 100% e
sensibilidade zero; “sempre positivo” tem o contrário.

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
| Incerteza | não reporta | bootstrap agrupado + validação repetida + aninhada |
| Normalidade | Shapiro global da glicemia | Shapiro por classe, nas duas variáveis + Q-Q |
| Erros | matriz de confusão | perfil de TP/FN/FP/TN por pressão e glicemia |
| Baselines | nenhum | políticas triviais + regressão logística |
| Duplicatas | não trata | quantifica, agrupa e mostra o efeito |
| Calibração | não avalia | curva de calibração + Brier/log-loss |
| Análise final | descritiva | crítica, com o que o dataset permite e não permite concluir |

## Auditoria da resolução de referência

O [commit `9fcc035`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/commit/9fcc035abbddba3889ebe1c1ede46d124ba7f937)
entrega um notebook com `sweetviz`, Shapiro e Optuna. O que ele **não** cobre — e
que este projeto acrescenta:

1. **Split aleatório em uma base com 820 linhas duplicadas.** A precisão de 0,95
   da referência vira 0,946 ao replicar o split aleatório com apenas pressão, e
   cai para 0,904 com validação agrupada. O número não é generalização.
2. **Teste de normalidade errado para o modelo.** O Shapiro é aplicado à glicemia
   inteira, misturando as classes. O GaussianNB assume normalidade *dentro de
   cada classe*; testando por classe, as quatro combinações rejeitam a suposição
   (p < 0,05) — o que muda a leitura das probabilidades.
3. **Optuna para um espaço de três combinações.** Cinquenta trials para escolher
   entre `{glicemia}`, `{pressão}` e `{as duas}` é redundante; a ablação
   exaustiva cobre o espaço inteiro. A referência seleciona apenas pressão, mas
   o texto final afirma que as duas features eram importantes — uma contradição
   que o notebook não resolve.
4. **Precisão sem recall, sensibilidade, validação cruzada ou incerteza.** O
   projeto reporta as métricas que respondem à pergunta clínica, com intervalos
   de confiança e validação aninhada do limiar.
5. **Nenhuma análise dos erros.** Aqui os 47 falsos negativos e 18 falsos
   positivos são localizados na sobreposição de pressão (73–88), com glicemia
   mediana idêntica em todos os grupos.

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

`notebooks/desafio.ipynb` — 24 células, executado de ponta a ponta. A CI executa
o notebook inteiro a cada push.

## Estrutura

```text
src/naive_bayes_diabetes/
  dados.py        leitura, normalização, validação e chave de grupo
  perfil.py       balanceamento, distribuições, correlações e faixas
  features.py     matriz X/y e subconjuntos da ablação
  avaliacao.py    sensibilidade, especificidade, limiar e custo
  estatistica.py  bootstrap agrupado e comparação entre modelos
  modelo.py       GaussianNB, validação agrupada/aninhada, baselines e treino
  graficos.py     10 figuras
  relatorio.py    reports/relatorio.md (com a análise final)
  persistencia.py modelo.joblib + model_card.json
  cli.py          diabetes resumo | relatorio | prever | treinar
tests/            92 testes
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
- **Versões fixadas** — `scikit-learn==1.9.1` para que os números do relatório
  sejam reproduzíveis. A matriz de CI cobre Python 3.12 e 3.13; 3.10 saiu do
  suporte em outubro de 2026.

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
