# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

## [0.1.0] - 2026-12-10

### Adicionado

- Leitura e validação do dataset oficial do desafio (995 registros, 3 colunas,
  150 medições distintas).
- Análise exploratória com balanceamento, distribuições por classe, correlações
  e taxa de diabetes por faixa.
- Diagnóstico de repetições: 820 linhas idênticas, 25 pares com rótulos
  conflitantes e o efeito no split aleatório.
- GaussianNB com validação cruzada agrupada pela medição (`StratifiedGroupKFold`).
- Comparação entre split aleatório e agrupado, com ablação de glicemia e pressão.
- Avaliação com sensibilidade, especificidade, precisão, F1, acurácia, ROC-AUC,
  PR-AUC, Brier e log-loss.
- Limiar clínico de 90% de sensibilidade, maximizando especificidade.
- Bootstrap agrupado para intervalos de confiança e comparação pareada entre
  conjuntos de features (ΔAUC e Δacurácia).
- Validação repetida e validação aninhada da escolha do limiar.
- Teste de normalidade por classe (Shapiro-Wilk) e Q-Q para as duas variáveis.
- Análise dos erros: perfil de TP, FN, FP e TN por pressão e glicemia.
- Análise de custo com custos explícitos (FN R$ 1.000, FP R$ 50).
- Curva de calibração e parâmetros por classe.
- Relatório em Markdown com análise final crítica e dez figuras.
- CLI `diabetes resumo | relatorio | prever | treinar` e persistência com model
  card.
- Notebook executável com 24 células, validado pela CI.
- 87 testes e CI em Python 3.10–3.13.

[Não lançado]: https://github.com/diegobelarmino/naive-bayes-diabetes/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/naive-bayes-diabetes/releases/tag/v0.1.0
