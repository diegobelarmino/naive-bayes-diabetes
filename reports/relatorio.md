# Classificação de diabetes com Naive Bayes

Desafio da Rocketseat: prever diabetes a partir de glicemia e pressão arterial com Gaussian Naive Bayes. O diferencial não é o algoritmo — é a avaliação: validação agrupada por medição, sensibilidade e especificidade, limiar clínico e uma análise honesta do que o dataset permite concluir.

## Resumo

| Item | Resultado |
| --- | --- |
| Registros | 995 (845 repetem uma medição) |
| Medições distintas | 150 |
| Prevalência de diabetes | 50,05% |
| Modelo | GaussianNB com glicemia e pressão arterial |
| Validação | 5 folds agrupados pela medição (out-of-fold) |
| ROC-AUC | 0,981 [0,967; 0,989] |
| PR-AUC | 0,983 |
| Brier | 0,050 |
| Limiar clínico | 0,69 (sensibilidade ≥ 90,00%) |
| Sensibilidade / especificidade | 0,906 / 0,964 |
| Precisão no limiar clínico | 0,962 |
| Acurácia no limiar clínico | 93,47% |

> **Achado principal:** o sinal está quase todo na pressão arterial. Sozinha, ela já alcança ROC-AUC de 0,971; glicemia sozinha fica em 0,706. As duas juntas chegam a 0,981. O resultado é forte para este dataset, mas a base tem 150 medições distintas para 995 linhas e 25 pares com rótulos conflitantes — o que limita qualquer conclusão clínica. A validação agrupada é o que impede o resultado de ser inflado por vazamento.

## 1. Origem dos dados

O CSV é o dataset oficial do desafio, extraído do zip disponibilizado na seção de recursos e também presente no repositório `rocketseat-education/Desenvolvimento-de-IA` em `ia-para-produtos-desafio-naive-bayes/datasets/diabetes.csv` (hash idêntico). São 995 registros e três colunas, sem valores nulos.

| Coluna | Papel |
| --- | --- |
| `glicemia` | nível de glicose no sangue; variável de entrada |
| `pressao_arterial` | pressão arterial; variável de entrada |
| `diabetes` | alvo: 1 = paciente com diabetes, 0 = sem diabetes |

## 2. Análise exploratória

| Classe | Pacientes | Proporção |
| --- | --- | --- |
| Sem diabetes | 497 | 49,95% |
| Com diabetes | 498 | 50,05% |

As classes estão praticamente equilibradas (50/50). Isso torna a acurácia menos enganosa do que em bases desbalanceadas, mas ainda não responde à pergunta que importa: quantos casos a triagem deixa passar?

| Variável | Média sem | Média com | Desvio sem | Desvio com | Diferença |
| --- | --- | --- | --- | --- | --- |
| glicemia | 44,09 | 44,52 | 3,70 | 8,73 | +1,0% |
| pressao_arterial | 86,74 | 71,65 | 4,59 | 6,28 | -17,4% |

A pressão arterial cai de ~87 para ~72 entre as classes; a glicemia fica praticamente igual. A correlação confirma: pressão é a variável que separa, glicemia quase não contribui.

| Variável | Correlação com diabetes |
| --- | --- |
| pressao_arterial | -0,808 |
| glicemia | 0,032 |

### O problema escondido: medições repetidas

| Métrica | Valor |
| --- | --- |
| Linhas | 995 |
| Medições distintas | 150 |
| Linhas que repetem uma medição | 845 |
| Linhas idênticas (incluindo o alvo) | 820 |
| Pares com rótulos conflitantes | 25 |
| Linhas nesses pares conflitantes | 410 |

Há 150 medições distintas para 995 linhas. Pior: 25 pares aparecem com os dois rótulos, ou seja, a mesma glicemia e a mesma pressão foram associadas a pacientes com e sem diabetes. Isso é ruído irredutível: nenhum modelo consegue acertar os dois lados de um par conflitante.


Um split aleatório coloca a mesma medição em treino e teste. O modelo decora a medição e a métrica sobe. A validação deste projeto usa `StratifiedGroupKFold`, mantendo todas as linhas de uma medição na mesma dobra.

| Glicemia / pressão | Linhas | Taxa de diabetes | Rótulos distintos |
| --- | --- | --- | --- |
| 45 / 88 | 35 | 5,71% | 2 |
| 45 / 85 | 34 | 2,94% | 2 |
| 45 / 87 | 32 | 3,12% | 2 |
| 45 / 90 | 30 | 0,00% | 1 |
| 40 / 87 | 29 | 3,45% | 2 |
| 45 / 83 | 27 | 3,70% | 2 |
| 40 / 88 | 26 | 0,00% | 1 |
| 45 / 82 | 24 | 16,67% | 2 |

## 3. Metodologia

- **Modelo:** `GaussianNB`. Cada variável é modelada como normal dentro de cada classe; o modelo combina as verossimilhanças com a prior das classes.
- **Sem padronização:** Naive Bayes gaussiano estima média e variância por classe; mudar a escala não muda a decisão.
- **Validação:** 5 folds estratificados e agrupados pela medição. Todas as probabilidades reportadas são out-of-fold; o modelo final é treinado em 100% da base.
- **Métrica de seleção:** ROC-AUC, porque não depende do limiar. O limiar é escolhido depois, por política clínica.
- **Limiar:** o maior corte que ainda garante sensibilidade de 90,00%, maximizando a especificidade. A escolha privilegia não deixar passar casos; o custo é um número maior de alarmes falsos.

## 4. Split aleatório vs. agrupado, e ablação

A tabela repete o experimento com e sem agrupamento. A diferença é pequena com as duas features, mas fica clara no modelo de uma variável só — que é justamente o que a resolução de referência usa.

| Features | Split | Acurácia | Sensibilidade | Especificidade | Precisão | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| duas features | aleatório | 0,931 | 0,934 | 0,928 | 0,928 | 0,981 |
| duas features | agrupado por medição | 0,934 | 0,936 | 0,932 | 0,932 | 0,981 |
| só pressão | aleatório | 0,919 | 0,888 | 0,950 | 0,946 | 0,972 |
| só pressão | agrupado por medição | 0,907 | 0,910 | 0,903 | 0,904 | 0,971 |

Com apenas pressão arterial, o split aleatório sobe a precisão para 0,946 — perto dos 0,95 relatados na referência. Com agrupamento, cai para 0,904. Parte do número da referência é vazamento de medições repetidas.

| Features | Acurácia | Sensibilidade | Especificidade | Precisão | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| glicemia | 0,676 | 0,544 | 0,809 | 0,740 | 0,706 | 0,759 |
| pressão arterial | 0,907 | 0,910 | 0,903 | 0,904 | 0,971 | 0,973 |
| glicemia + pressão | 0,934 | 0,936 | 0,932 | 0,932 | 0,981 | 0,983 |

A ablação mostra o tamanho real de cada variável: pressão sozinha chega a 0,907 de acurácia; glicemia sozinha fica em 0,676. As duas juntas sobem para 0,934. Glicemia acrescenta pouco — em ordenação, de forma consistente; em acurácia no limiar 0,5, o ganho é inconclusivo. O modelo com as duas é o que faz sentido entregar pela ROC-AUC, desde que essa distinção fique explícita.


O bootstrap agrupado separa duas conclusões que costumam ser misturadas:

- **Ordenação:** ΔAUC de 0,010 [0,003; 0,019], p ≈ 0,002. A glicemia melhora a ordenação de forma consistente.
- **Acurácia no limiar 0,50:** Δ de 2,71% [0,00%; 7,30%], p ≈ 0,058. O intervalo tangencia zero; não há evidência forte de ganho de acurácia.

Como a seleção do modelo foi por ROC-AUC, manter as duas variáveis é defensável. Quem otimiza acurácia a 0,5 pode preferir apenas pressão — e agora tem o número para tomar essa decisão, em vez de aceitar a escolha do Optuna sem discussão.


### Comparação com alternativas

| Modelo | Acurácia | Sensibilidade | Especificidade | Precisão | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| GaussianNB | 0,934 | 0,936 | 0,932 | 0,932 | 0,981 |
| Regressão logística | 0,931 | 0,918 | 0,944 | 0,942 | 0,975 |
| Sempre negativo | 0,499 | 0,000 | 1,000 | 0,000 | 0,500 |
| Sempre positivo | 0,501 | 1,000 | 0,000 | 0,501 | 0,500 |

A regressão logística chega perto, mas fica atrás do GaussianNB em AUC. Isso não prova que Naive Bayes é superior em geral; prova que, com duas variáveis e 150 medições, o ganho de um modelo mais flexível não se materializa. As duas políticas triviais mostram o resto: 'sempre negativo' tem especificidade 100% e sensibilidade zero; 'sempre positivo' tem o contrário. Sensibilidade ou especificidade isoladas são fáceis de maximizar — e inúteis.

## 5. Avaliação

| Limiar | Sensibilidade | Especificidade | Precisão | F1 | Acurácia | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 0,50 | 0,936 | 0,932 | 0,932 | 0,934 | 0,934 | 0,981 |
| 0,69 (clínico) | 0,906 | 0,964 | 0,962 | 0,933 | 0,935 | 0,981 |

### Incerteza e estabilidade

Intervalos de 95% por bootstrap agrupado, reamostrando a medição inteira (1.000 réplicas). A dependência entre linhas repetidas é preservada.

| Métrica | Valor | IC 95% |
| --- | --- | --- |
| roc_auc | 0,981 | [0,967; 0,989] |
| acuracia | 0,935 | [0,902; 0,959] |
| sensibilidade | 0,906 | [0,847; 0,951] |
| especificidade | 0,964 | [0,923; 0,989] |
| precisao | 0,962 | [0,928; 0,988] |
| brier | 0,050 | [0,035; 0,069] |

A AUC é estável, mas a sensibilidade tem o intervalo mais largo: 84,68% a 95,09%. Com 47 falsos negativos, essa incerteza é esperada e precisa aparecer no relatório. Um número pontual de 90,6% esconde que o próximo conjunto de pacientes pode ficar bem abaixo disso.


### A escolha do limiar também precisa ser validada

Na avaliação aparente, o limiar é escolhido nas mesmas previsões em que é medido. A validação aninhada escolhe o limiar com validação interna no treino de cada fold externo e só então mede no fold de teste — uma estimativa honesta da política, não do número escolhido a posteriori.

| Estimativa | Sensibilidade | Especificidade | Acurácia | ROC-AUC |
| --- | --- | --- | --- | --- |
| Aparente (limiar único) | 0,906 | 0,964 | 0,935 | 0,981 |
| Aninhada (limiar por fold) | 0,908 | 0,956 | 0,932 | 0,981 |
| Limiar fixo, 5 partições (média) | 0,883 | 0,976 | 0,929 | 0,980 |

A validação aninhada confirma o procedimento: sensibilidade de 90,76% com especificidade de 95,57%. Mas os limiares escolhidos em cada fold variam de 0,59 a 0,76 (mediana 0,61). Fixar 0,69 sem recalibrar não transporta a promessa de 90% para outra amostra — é o tipo de detalhe que um único split esconde.

A tabela abaixo repete a validação agrupada com cinco partições diferentes, mantendo o limiar fixo. A variação é efeito da partição, não do corte.

| Partição | Acurácia | Sensibilidade | Especificidade | ROC-AUC |
| --- | --- | --- | --- | --- |
| seed 0 | 0,933 | 0,900 | 0,966 | 0,980 |
| seed 1 | 0,930 | 0,882 | 0,978 | 0,981 |
| seed 2 | 0,930 | 0,878 | 0,982 | 0,981 |
| seed 3 | 0,926 | 0,880 | 0,972 | 0,980 |
| seed 4 | 0,930 | 0,878 | 0,982 | 0,980 |
| média ± desvio | 0,929 ± 0,003 | 0,883 ± 0,009 | 0,976 ± 0,007 | 0,980 ± 0,000 |

### Matriz de confusão no limiar clínico

| Matriz de confusão | Previsto sem diabetes | Previsto com diabetes |
| --- | --- | --- |
| Real sem diabetes | 479 | 18 |
| Real com diabetes | 47 | 451 |

Dos 498 pacientes com diabetes, 451 foram identificados (90,56%) e 47 passaram. Entre os saudáveis, 18 foram encaminhados sem necessidade. Em triagem, esse é o erro preferível — desde que haja confirmação diagnóstica depois.


No limiar 0,50 a sensibilidade é 93,57% e a especificidade é 93,16%. Subir para 0,69 troca alguns casos detectados por menos alarmes falsos; a escolha depende da política de triagem.

## 6. Limiar e custo

Os custos abaixo são hipóteses para discutir o trade-off, não valores de um hospital real: R$ 1.000,00 por caso não detectado e R$ 50,00 por encaminhamento desnecessário (razão 20:1).

| Política | Limiar | Sensibilidade | Especificidade | Precisão | Custo |
| --- | --- | --- | --- | --- | --- |
| Padrão | 0,50 | 0,936 | 0,932 | 0,932 | R$ 33.700,00 |
| Sensibilidade ≥ 90% | 0,69 | 0,906 | 0,964 | 0,962 | R$ 47.900,00 |
| Custo mínimo | 0,08 | 0,990 | 0,634 | 0,730 | R$ 14.100,00 |

O custo mínimo aparece em 0,08 e detecta 99,00% dos casos, ao preço de 36,62% de alarmes falsos. É a política coerente com uma razão de custo 20:1, mas exige capacidade para revisar muita gente. O limiar de 90% de sensibilidade é mais contido e continua sendo uma escolha defensável para triagem.

O ponto importante: o limiar não é 0,5 por natureza. Ele codifica uma decisão sobre erros. Reportar só acurácia esconde essa decisão.

## 7. Calibração e interpretação

| Probabilidade prevista | Frequência observada |
| --- | --- |
| 0,006 | 0,012 |
| 0,033 | 0,030 |
| 0,208 | 0,180 |
| 0,858 | 0,825 |
| 0,996 | 1,000 |
| 1,000 | 1,000 |

O Brier de 0,050 e o log-loss de 0,171 indicam probabilidades razoavelmente calibradas, com alguma instabilidade nas faixas intermediárias — justamente onde há menos casos. Para triagem, a ordem dos pacientes importa mais que o valor exato da probabilidade; para comunicar risco, a calibração importa.

| Variável | Média sem | Média com | Variância sem | Variância com |
| --- | --- | --- | --- | --- |
| glicemia | 44,09 | 44,52 | 13,67 | 76,07 |
| pressao_arterial | 86,74 | 71,65 | 21,03 | 39,38 |

Esses são os únicos parâmetros do modelo: duas médias e duas variâncias por classe. A pressão separa as classes; a glicemia tem médias quase iguais e variância maior nos positivos. O modelo é auditável, mas também expõe sua limitação: com só duas variáveis, ele não captura história clínica, idade, IMC, HbA1c ou medicação.


### A suposição de normalidade, testada por classe

O GaussianNB assume normalidade **dentro de cada classe**. Testar a variável inteira, misturando as classes, não testa essa suposição — é o que a resolução de referência faz com a glicemia. Aqui o Shapiro-Wilk é aplicado às duas classes, para as duas variáveis.

| Variável | Classe | n | W | p-valor |
| --- | --- | --- | --- | --- |
| glicemia | sem diabetes | 497 | 0,846 | 1,27e-21 |
| glicemia | com diabetes | 498 | 0,971 | 2,40e-08 |
| pressao_arterial | sem diabetes | 497 | 0,985 | 4,78e-05 |
| pressao_arterial | com diabetes | 498 | 0,990 | 2,62e-03 |

Todas as combinações rejeitam a normalidade (p < 0,05), e o Q-Q mostra desvios nas caudas. A assimetria é de 0,09 para glicemia e -0,26 para pressão. Isso não invalida o modelo — a separação é grande —, mas obriga a tratar as probabilidades das pontas com cautela. O teste global da referência não mede a suposição do classificador; o teste por classe mede. A independência condicional também é aproximação: glicemia e pressão têm correlação de -0,16.


### Onde o modelo erra

| Resultado | n | Pressão mediana | Faixa de pressão | Glicemia mediana |
| --- | --- | --- | --- | --- |
| TP | 451 | 72,0 | 50–88 | 45,0 |
| FN | 47 | 82,0 | 78–88 | 45,0 |
| FP | 18 | 77,0 | 73–78 | 45,0 |
| TN | 479 | 87,0 | 78–100 | 45,0 |

Os 47 falsos negativos têm pressão mediana de 82,0, dentro da faixa dos verdadeiros positivos; os 18 falsos positivos ficam em 77,0. A glicemia mediana é igual em todos os grupos. O erro não vem de falta de calibração: vem da sobreposição real da pressão entre as classes, um teto que nenhum ajuste de hiperparâmetro resolve.

## 8. Análise final

**O modelo funciona bem neste dataset — e é importante dizer exatamente o que isso significa.** Com validação agrupada, ROC-AUC de 0,981 [0,967; 0,989] e, no limiar clínico, sensibilidade de 90,56% [84,68%; 95,09%] e especificidade de 96,38%. Para uma base com duas variáveis, é um resultado forte. Mas a maior parte dele vem de uma variável só: pressão arterial.


A amplitude do intervalo da sensibilidade não é um detalhe: com 47 falsos negativos, o próximo conjunto de pacientes pode ficar abaixo dos 90% prometidos. Por isso o projeto reporta incerteza, repete a validação com partições diferentes e mostra onde os erros se concentram — em vez de vender um único número.


A glicemia, que seria a variável mais óbvia para diabetes, quase não separa as classes neste recorte (ROC-AUC de 0,706 sozinha). Isso não significa que glicemia seja irrelevante na medicina; significa que, nesta base sintética e pequena, a forma como ela foi gerada não carrega o sinal que carregaria em exames reais. O projeto não pode confundir os dois níveis.


A base tem 995 linhas, mas apenas 150 medições distintas. Há 820 linhas idênticas e 25 pares com rótulos conflitantes. Um split aleatório mistura essas medições entre treino e teste e produz números otimistas; a validação agrupada corrige isso. A resolução de referência usa split aleatório, seleciona apenas pressão com Optuna e relata precisão de 0,95 sem recall, sensibilidade ou validação cruzada. O número é real para o experimento dela, mas não é uma estimativa honesta de generalização.


**O que este projeto entrega a mais:** separação explícita entre treino e avaliação por medição, comparação com split aleatório, ablação das duas variáveis com bootstrap pareado, baselines triviais e regressão logística, sensibilidade e especificidade, intervalos de confiança, estabilidade entre partições, teste de normalidade por classe, análise dos erros, limiar escolhido por política clínica, custo e calibração. É a diferença entre um notebook que acerta a base e um projeto que sabe o que o número significa.


**O que ainda falta para uso real:** validação externa em dados clínicos verdadeiros, variáveis relevantes (HbA1c, glicemia de jejum, idade, IMC, histórico familiar), calibração prospectiva, análise de subgrupos e aprovação regulatória. O modelo é educacional e de triagem; não é diagnóstico.

## 9. Limitações

- Base pequena (995 linhas) e com apenas 150 medições distintas.
- 820 linhas duplicadas e 25 pares com rótulos conflitantes: há ruído irredutível.
- O sinal está concentrado na pressão arterial; glicemia acrescenta pouco.
- GaussianNB assume normalidade e independência condicional, ambas aproximações.
- Os custos (R$ 1.000 e R$ 50) são hipóteses para discutir o limiar.
- Validação agrupada reduz o vazamento, mas não substitui validação externa.
- Nenhuma conclusão clínica deve ser tirada deste experimento.

## 10. Figuras

### Distribuição das classes

![Distribuição das classes](balanceamento.png)

### Glicemia e pressão por classe

![Glicemia e pressão por classe](distribuicoes.png)

### Q-Q por classe: a suposição de normalidade

![Q-Q por classe: a suposição de normalidade](normalidade.png)

### Dispersão e fronteira de decisão

![Dispersão e fronteira de decisão](dispersao.png)

### Medições repetidas e mistura de rótulos

![Medições repetidas e mistura de rótulos](pares_repetidos.png)

### Curvas ROC e precisão-revocação

![Curvas ROC e precisão-revocação](curvas.png)

### Métricas por limiar

![Métricas por limiar](limiar.png)

### Matriz de confusão no limiar clínico

![Matriz de confusão no limiar clínico](matriz_confusao.png)

### Onde o modelo erra: pressão por resultado

![Onde o modelo erra: pressão por resultado](erros.png)

### Calibração e distribuição das probabilidades

![Calibração e distribuição das probabilidades](calibracao.png)

## 11. Como rodar

```bash
pip install -e ".[dev,notebook]"
diabetes resumo
diabetes relatorio
diabetes prever --glicemia 45 --pressao 88
diabetes treinar
pytest
```

