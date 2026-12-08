# AERIS - Arquitetura neural

## Objetivo

Sistema experimental de inteligência artificial aplicado
à qualidade do ar, com modelos próprios e sem utilização
de modelos externos pré-treinados.

## Componentes selecionados

| Componente | Parâmetros |
|---|---:|
| CVAE ambiental | 3.200 |
| Transformer Encoder do chat | 21.737 |
| Classificador lexical v05 | 201.648 |
| Transformer Decoder v05 | 134.217 |
| Total | 360.802 |

Os componentes foram treinados separadamente.

## CVAE ambiental

Modelo variacional condicionado à temperatura e à
velocidade do vento.

- Espaço latente de quatro dimensões.
- Camada oculta com 48 neurônios.
- Ativação tanh.
- Saída com 24 concentrações horárias de PM2,5.
- Regularização KL e penalização temporal.

A saída representa cenários sintéticos condicionados,
não medições reais ou previsões meteorológicas.

## Transformer Encoder

Modelo de classificação de intenções do chat original.

- Embedding de 32 dimensões.
- Quatro cabeças de atenção.
- Dois blocos Transformer.
- Nove classes de intenção.

O chat original utiliza classificação, regras e
respostas previamente elaboradas.

## Classificador lexical v05

Representação TF-IDF baseada em palavras, bigramas
e n-grams de caracteres.

A classificação utiliza uma camada neural linear
com 48 classes conceituais.

O treinamento utiliza AdamW, entropia cruzada,
label smoothing e ponderação das classes.

## Transformer Decoder v05

- Embedding de 64 dimensões.
- Quatro cabeças de atenção.
- Dois blocos Transformer.
- Dimensão de cada cabeça: 16.
- Tokenização híbrida de palavras e caracteres.
- Geração autorregressiva.
- Condicionamento por token conceitual.
- Inicialização aleatória dos pesos.

### Atenção causal

Atenção(Q,K,V) = softmax(QK^T / sqrt(d_k) + M)V

A matriz M impede o acesso às posições futuras.

Q, K e V são projeções aprendidas da representação
contextual dos tokens.

### Aprendizagem

A saída do modelo contém logits sobre o vocabulário.
A entropia cruzada quantifica o erro da previsão.

A retropropagação calcula os gradientes da perda.
O otimizador AdamW atualiza os parâmetros.

As posições de preenchimento dos alvos são excluídas
do cálculo da perda.

### Inferência

Pergunta -> TF-IDF -> classificador -> abstenção
-> token conceitual -> Decoder -> resposta.

O Decoder gera os tokens sequencialmente até EOS
ou até atingir o limite de contexto.

Na versão v05, o Decoder recebe somente o conceito.
Portanto, sua geração é restrita aos conhecimentos
canônicos aprendidos e não possui memória conversacional.
