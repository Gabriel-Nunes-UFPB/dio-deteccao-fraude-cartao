# Detecção de fraude em transações de cartão de crédito

Projeto de classificação com dados reais, do tratamento à explicação do modelo. Todo o trabalho está no notebook
[`deteccao_fraude.ipynb`](deteccao_fraude.ipynb), com as saídas salvas.

**Resultado no teste:** o modelo final encontra **80 das 95 fraudes** (recall 0,84), com precisão de 0,32 e
172 alarmes falsos em 56.746 transações. O limiar foi escolhido pelo custo de cada erro em reais.

## O problema

A base [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB) tem 284.807 transações
de cartão, das quais 492 são fraude (**0,17%**). `Time` marca o momento, `Amount` o valor, `Class` a resposta
(1 = fraude) e `V1`–`V28` são variáveis anonimizadas por PCA.

Esse desbalanceamento muda a forma de avaliar: um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia
e não encontra nenhuma fraude**. Por isso a avaliação olha para a classe de fraude:

- **Recall:** quantas das fraudes reais o modelo encontrou.
- **Precisão:** quantas das transações marcadas como fraude eram mesmo fraude.
- **F1:** o equilíbrio entre as duas.
- **PR-AUC:** a qualidade da curva precisão × recall em todos os limiares.

## Preparação dos dados

1. Removi as 1.081 linhas duplicadas (19 delas fraudes), para a mesma transação não cair no treino e no teste. Ficaram 283.726 linhas e 473 fraudes.
2. Criei o log do valor com `np.log1p`.
3. Testei variáveis de comportamento no tempo (hora, intervalo desde a transação anterior, quantidade recente, repetição do mesmo valor),
   sempre olhando só o passado. Não houve ganho mensurável na validação, então o modelo usa `V1`–`V28`, o log do valor e `Time`.
4. Separei 80% para treino e 20% para teste com `stratify`.
5. Coloquei o `StandardScaler` dentro do `Pipeline`, para a média e o desvio serem aprendidos só no treino.

Variáveis, hiperparâmetros, limiar e modelo final foram escolhidos **apenas com o treino** (validação cruzada). O teste serve só para medir.

## Comparação entre os modelos

Teste, classe de fraude, limiar padrão de 0,5, ordenado por recall:

| Modelo | Recall | Precisão | F1 | PR-AUC | Alarmes falsos |
|---|---:|---:|---:|---:|---:|
| Regressão logística `balanced` | 0,874 | 0,055 | 0,104 | 0,677 | 1.415 |
| Naive Bayes | 0,811 | 0,058 | 0,107 | 0,076 | 1.263 |
| HistGradientBoosting `balanced` | 0,811 | 0,333 | 0,472 | 0,714 | 154 |
| **XGBoost** (`scale_pos_weight`) | 0,789 | 0,926 | **0,852** | **0,814** | 6 |
| Random Forest `balanced` | 0,726 | 0,945 | 0,821 | 0,804 | 4 |
| Extra Trees `balanced` | 0,726 | 0,986 | 0,836 | 0,813 | 1 |
| Regressão logística (baseline) | 0,589 | 0,848 | 0,696 | 0,701 | 10 |
| Ingênuo (sempre "normal") | 0,000 | 0,000 | 0,000 | 0,002 | 0 |

O maior recall da tabela vem com 1.415 alarmes falsos. Olhar só uma métrica engana, seja a acurácia, seja o recall.

![Curvas ROC e precisão-recall](images/curvas_roc_pr.png)

A curva ROC faz todos parecerem bons (AUC de 0,93 a 0,96). A curva precisão × recall mostra a diferença real.

### Peso de classe, undersampling ou oversampling?

Validação cruzada no treino (recall / precisão), com a reamostragem aplicada só na parte de treino de cada dobra:

| Estratégia | Reg. logística | Random Forest | XGBoost |
|---|---:|---:|---:|
| Nenhuma | 0,61 / 0,87 | 0,78 / 0,93 | 0,77 / 0,94 |
| Peso de classe | 0,91 / 0,06 | 0,80 / 0,92 | 0,83 / 0,88 |
| Undersampling | 0,92 / 0,04 | 0,90 / 0,06 | 0,91 / 0,04 |
| Oversampling | 0,91 / 0,06 | 0,79 / 0,93 | 0,82 / 0,88 |
| SMOTE | 0,91 / 0,05 | 0,82 / 0,89 | 0,84 / 0,57 |

O undersampling vence em recall e perde feio em precisão: são milhares de alarmes falsos.

## Ajuste de hiperparâmetros e limiar

Rodei o `GridSearchCV` em regressão logística, Random Forest e XGBoost, escolhendo pelo **recall**. Como o recall puro elegia
modelos com precisão de 6% a 48%, a regra usada foi: maior recall entre as configurações com precisão de pelo menos 50%.
Guardei também, de cada busca, a configuração de **maior PR-AUC**.

Baixar o limiar de 0,5 para 0,3 pega mais fraudes, mas o efeito depende do modelo (teste):

| Modelo | Limiar | Recall | Precisão | Fraudes encontradas | Alarmes falsos |
|---|---:|---:|---:|---:|---:|
| Random Forest `balanced` | 0,50 | 0,726 | 0,945 | 69 | 4 |
| Random Forest `balanced` | 0,30 | 0,789 | 0,915 | 75 | 7 |
| XGBoost eleito pelo recall | 0,50 | 0,842 | 0,430 | 80 | 106 |
| XGBoost eleito pelo recall | 0,30 | 0,853 | 0,273 | 81 | 216 |

## Calibração e limiar pelo custo em reais

**Modelo final:** XGBoost de maior PR-AUC na busca (`max_depth=5`, 400 árvores, `scale_pos_weight=24.5`), com calibração
sigmoide. Os modelos com peso alto exageravam as probabilidades, e a calibração corrige isso:

![Calibração antes e depois](images/calibracao.png)

Premissas de custo, que são minhas e **não vêm da base**: fraude que passa custa o valor da transação (`Amount` tratado como
euros, a R$ 6,00) e alarme falso custa R$ 10. O limiar que minimiza o custo no treino é **1% de probabilidade calibrada**.

O mesmo modelo no teste, por política de decisão:

| Política | Recall | Precisão | F1 | Fraudes encontradas | Alarmes falsos | Custo |
|---|---:|---:|---:|---:|---:|---:|
| Não fazer nada | 0,000 | 0,000 | 0,000 | 0 | 0 | R$ 88.598 |
| Limiar 0,5 | 0,768 | 0,961 | 0,854 | 73 | 3 | R$ 22.785 |
| Limiar 0,3 | 0,779 | 0,914 | 0,841 | 74 | 7 | R$ 22.825 |
| Precisão ≥ 80% | 0,811 | 0,778 | 0,794 | 77 | 22 | R$ 22.917 |
| **Limiar único de custo (1%)** | **0,842** | **0,318** | **0,461** | **80** | **172** | **R$ 21.699** |
| Limiar por transação | 0,726 | 0,227 | 0,346 | 69 | 235 | R$ 14.943 |

Como ler esta tabela:

- O limiar de custo pega mais fraudes, mas **o ganho em reais sobre 0,5 é pequeno** e vem com muito mais alarmes. Se o alarme
  falso custar mais de R$ 10 para o negócio, 0,5 ou a regra de precisão são escolhas melhores.
- O limiar por transação (`p > custo / (valor + custo)`) saiu mais barato no teste, mas perdeu no treino, onde a escolha é feita.
- Variando o alarme falso de R$ 2 a R$ 200, o recall vai de 0,88 a 0,76 e os alarmes, de 1.355 a 1.

## Quanto confiar nesses números

- **Poucas fraudes no teste:** por bootstrap, o intervalo de 95% do recall vai de 0,77 a 0,92, e o do custo, de R$ 6.500 a
  R$ 42.000. Comparando modelos no treino, o recall do final é claramente maior, mas **nenhuma diferença de custo é clara**.
  Há combinações mais baratas no treino (um Random Forest com limiar por transação, com 1.118 alarmes falsos) que não se
  distinguem dele.
- **Só dois dias:** treinando no passado e testando no futuro, o recall fica entre 0,77 e 0,91, mas a precisão cai para 0,11 a
  0,22 e a perda evitada varia de 44% a 91%. A divisão aleatória é otimista para uso real.

## O que o SHAP mostrou

![Resumo do SHAP](images/shap_resumo.png)

- Valores **baixos** de `V14`, `V12`, `V10` e `V3` e **altos** de `V4` e `V11` empurram a decisão para fraude. `V14` é de longe a mais importante.
- O **alarme falso** analisado tem o mesmo padrão de uma fraude (`V14`, `V10` e `V12` muito baixos): é caso para revisão humana.
- A **fraude perdida** analisada vale R$ 3.294 e tem `V14`, `V4` e `V12` dentro do normal: o modelo não a distingue de uma compra comum.

![Exemplo de alarme falso explicado pelo SHAP](images/shap_alarme_falso.png)

Como as variáveis são anônimas (PCA), a explicação diz quais pesaram, mas não o que significam no negócio.

## O que mudei em relação ao roteiro da Expert

- Removi duplicatas antes de separar treino e teste.
- A padronização fica dentro do `Pipeline`, ajustada só no treino.
- Além do recall no `GridSearchCV` (com um piso de precisão), usei a configuração de maior PR-AUC.
- Levei Random Forest e XGBoost para o `Pipeline` com ajuste de limiar.
- Comparei peso de classe, undersampling, oversampling e SMOTE.
- Calibrei as probabilidades e escolhi o limiar pelo custo em reais, em vez de fixar em 0,3 (mostro os dois).
- Medi a incerteza com bootstrap e a estabilidade com divisões no tempo.
- Testei variáveis de comportamento no tempo e mais modelos (Extra Trees, HistGradientBoosting, Naive Bayes).
- Expliquei casos individuais, incluindo os erros.

## Limitações e próximos passos

- As 95 fraudes do teste e os dois dias de base continuam sendo o limite: só mais dados resolvem.
- Os custos são premissas; câmbio, custo do alarme e perda por fraude precisam vir do negócio (`CAMBIO` e `CUSTO_ALARME_FALSO` no notebook).
- Compras de valor zero quase nunca compensam ser alertadas pelo custo; "testes de cartão" pediriam uma regra própria.
- Próximos passos: recalibrar periodicamente, obter mais dias de dados e definir os custos reais com a área de fraude.

## Como executar

Testado com Python 3.12. A execução completa leva cerca de 1 hora (8 núcleos), principalmente na busca de hiperparâmetros
e na comparação das estratégias de balanceamento.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook deteccao_fraude.ipynb
```

A base (~150 MB) **não está no repositório**, porque passa do limite de 100 MB do GitHub. Na primeira execução o notebook a baixa
[deste link](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) para a pasta `docs/`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `deteccao_fraude.ipynb` | Análise completa, com tabelas e curvas salvas |
| `images/` | Gráficos gerados pelo notebook |
| `requirements.txt` | Versões das bibliotecas |
