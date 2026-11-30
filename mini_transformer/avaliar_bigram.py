
import math
import torch

from preparar_dados import (
    caracteres,
    tokens_treino,
    loader_validacao
)

# Tamanho do vocabulario
V = len(caracteres)

# Contar pares consecutivos de caracteres
pares = tokens_treino[:-1] * V + tokens_treino[1:]

contagens = torch.bincount(
    pares,
    minlength=V * V
).reshape(V, V).float()

# Suavizacao de Laplace
alpha = 1.0

probabilidades = (
    (contagens + alpha)
    / (contagens.sum(dim=1, keepdim=True) + alpha * V)
)

# Avaliar o Bigram
perda_total = 0.0
acertos = 0
total = 0

with torch.no_grad():
    for x, y in loader_validacao:

        # Probabilidade do proximo caractere
        prob_corretas = probabilidades[x, y]

        perda_total += (
            -torch.log(prob_corretas)
        ).sum().item()

        # Caractere mais provavel
        previsoes = probabilidades[x].argmax(dim=-1)

        acertos += (previsoes == y).sum().item()
        total += y.numel()

entropia = perda_total / total
perplexidade = math.exp(entropia)
acuracia = 100 * acertos / total

print("\n--- AVALIACAO BIGRAM AERIS 2.0 ---")
print("Previsoes avaliadas:", total)
print("Entropia cruzada:", round(entropia, 4))
print("Perplexidade:", round(perplexidade, 4))
print("Acuracia:", round(acuracia, 2), "%")

print("\n--- COMPARACAO COM TRANSFORMER ---")

print("Transformer - Entropia: 2.5471")
print("Transformer - Perplexidade: 12.7703")
print("Transformer - Acuracia: 27.21%")

if entropia > 2.5471:
    print("\nTransformer obteve menor entropia.")
else:
    print("\nBigram obteve menor entropia.")
