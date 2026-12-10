# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev,notebook]"
diabetes resumo
diabetes relatorio
diabetes prever --glicemia 45 --pressao 88
diabetes treinar
pytest
ruff check .
ruff format --check .
```

## Regras

- **Nunca usar split aleatório.** A base tem 150 medições distintas para 995
  linhas; o grupo é `(glicemia, pressao_arterial)`. Use `StratifiedGroupKFold`.
- **Nunca reportar só acurácia.** Toda avaliação deve trazer sensibilidade e
  especificidade; o problema clínico tem custos assimétricos.
- **O limiar é uma decisão.** O padrão do projeto é 90% de sensibilidade,
  maximizando especificidade. Não troque para 0,5 por hábito.
- **Reporte incerteza.** Toda métrica principal deve vir com bootstrap agrupado;
  a escolha do limiar deve ser validada também de forma aninhada.
- **Teste normalidade por classe**, não na variável inteira: é a suposição do
  GaussianNB.
- **Olhe os erros.** A conclusão precisa localizar falsos negativos e falsos
  positivos, não só contá-los.
- **Nenhum número à mão no relatório.** Tudo vem de `src/naive_bayes_diabetes/`.
- **A base é a oficial do desafio** (`data/raw/diabetes.csv`); não gerar dados
  sintéticos.
- **Aviso médico explícito** no README, no relatório, no model card e na CLI.
- **Mudança de comportamento exige teste.**
- **Não copiar a resolução de referência.** Ela usa split aleatório e apenas
  precisão; o projeto existe para mostrar o que falta nessa avaliação.

## Estrutura

```text
src/naive_bayes_diabetes/dados.py       leitura, validação e chave de grupo
src/naive_bayes_diabetes/perfil.py      EDA e taxas
src/naive_bayes_diabetes/features.py    X/y e subconjuntos
src/naive_bayes_diabetes/avaliacao.py   métricas, limiar e custo
src/naive_bayes_diabetes/estatistica.py bootstrap agrupado e diferenças
src/naive_bayes_diabetes/modelo.py      validação agrupada, aninhada e treino
src/naive_bayes_diabetes/graficos.py    figuras (Agg somente na geração)
src/naive_bayes_diabetes/relatorio.py   Markdown
src/naive_bayes_diabetes/cli.py         argparse
```

## Armadilhas conhecidas

- 820 linhas são duplicatas completas e 25 pares têm rótulos conflitantes. O
  ruído é irredutível; não tente "resolver" com hiperparâmetro.
- `StratifiedGroupKFold` exige `groups`; sem isso o vazamento volta.
- GaussianNB não precisa de padronização; padronizar não muda a decisão.
- Não chamar `matplotlib.use("Agg")` no import: isso quebra o backend inline do
  notebook. O Agg é forçado apenas em `graficos.gerar_todas`.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.
- A pressão domina o sinal; qualquer texto que sugira que a glicemia é a
  responsável pelo resultado está errado para este dataset.
- O limiar escolhido no OOF principal não se transporta automaticamente: em
  outras partições a sensibilidade média cai para ~88%. Use a validação
  aninhada para medir a política e recalibre antes de implantar.
- O intervalo da sensibilidade é largo (~85%–95%): não venda o número pontual
  como garantia.
- As figuras são dez; a CI confere a contagem.
