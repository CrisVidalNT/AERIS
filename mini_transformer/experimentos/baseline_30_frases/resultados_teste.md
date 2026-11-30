# AERIS 2.0 — Experimento 1

## Objetivo
Avaliar um Mini Transformer causal na previsão do próximo caractere em textos ambientais.

## Arquitetura
- Transformer Decoder-Only
- 8.820 parâmetros treináveis
- 2 blocos Transformer
- 2 cabeças de atenção
- Embeddings de dimensão 16
- Contexto de 32 caracteres
- Vocabulário de 52 caracteres
- Otimizador AdamW

## Dados
- Corpus: 30 frases
- Treinamento: 24 frases
- Validação: 6 frases
- Teste adicional: 8 frases
- Caracteres-alvo avaliados: 480

## Treinamento
- Melhor época: 7
- Melhor perda de validação: 2.5471
- Early stopping: época 10

## Resultados do teste

| Modelo | Entropia cruzada | Perplexidade | Acurácia |
|---|---:|---:|---:|
| Frequência | 3.0191 | 20.4732 | 15.00% |
| Bigram | 2.6331 | 13.9171 | 31.25% |
| Transformer | 2.3702 | 10.6990 | 28.54% |

## Conclusão
O Transformer apresentou menor entropia cruzada e perplexidade que os modelos estatísticos de referência. O Bigram obteve maior acurácia.

A geração de texto ainda apresentou baixa coerência.

## Limitações
O corpus é pequeno e o teste contém apenas oito frases. Os resultados não demonstram compreensão de linguagem.

O teste já foi examinado e não deverá ser utilizado para selecionar novos hiperparâmetros.
