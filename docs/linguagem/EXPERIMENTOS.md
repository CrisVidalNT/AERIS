# Histórico experimental da AERIS

## Evolução

| Experimento | Respostas exatas na validação |
|---|---:|
| Treinamento misto | 0/24 |
| Alinhamento do prompt | 7/24 |
| Tokenização híbrida | 9/24 |
| Aprendizagem conceitual | 19/24 |
| Pooling contextual | 9/24 |
| Classificador lexical + Decoder | 22/24 |
| Decoder condicionado especializado | 22/24 |
| Arquitetura ampliada v05 | 40/48 |

As comparações são exploratórias. Os experimentos
utilizaram diferentes arquiteturas, tokenizações,
configurações e versões do corpus.

## Modelo selecionado

Gold v05, lote 02:

- 48 conceitos.
- 480 perguntas de treinamento.
- 48 perguntas de validação.
- 40 respostas exatas na validação.
- 20/24 acertos nos conceitos antigos.
- 20/24 acertos nos conceitos novos.
- 48/48 respostas canônicas reconstruídas.
- Melhor passo do Decoder: 250.
- Tempo total de treinamento: 125,12 segundos.

## Interpretação

A expansão dobrou o número de conceitos.

A redução da acurácia nos conceitos antigos indica
que a expansão do domínio também introduziu novas
dificuldades de classificação.

A fidelidade canônica mede reconstrução de conteúdo
aprendido, e não generalização independente.

## Rastreabilidade

Os experimentos foram registrados no MLflow.
Os checkpoints foram versionados no DVC.

Experimentos principais:

- AERIS_Transformer_Generativo
- AERIS_Arquitetura_Combinada
- AERIS_Avaliacao_Abstencao
- AERIS_Decoder_Condicionado
- AERIS_Conhecimento_Ampliado_V05
- AERIS_V05_Avaliacao_Abstencao

Os modelos não selecionados foram preservados para
análise científica e comparação posterior.
