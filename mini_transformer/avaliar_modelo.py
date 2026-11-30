
from pathlib import Path
import math
import torch
import torch.nn.functional as F

from modelo_linguagem import MiniTransformer
from preparar_dados import (
    loader_validacao,
    tokens_treino,
    caracteres
)

PASTA = Path(__file__).resolve().parent

# Carregar o modelo treinado
checkpoint = torch.load(
    PASTA / "modelo_transformer.pt",
    map_location="cpu",
    weights_only=True
)

modelo = MiniTransformer(
    **checkpoint["configuracao"]
)

modelo.load_state_dict(checkpoint["modelo"])
modelo.eval()

vocab_size = len(caracteres)

# Modelo de referencia:
# probabilidade pela frequencia de cada caractere
frequencias = torch.bincount(
    tokens_treino,
    minlength=vocab_size
).float()

# Suavizacao de Laplace
prob_baseline = (frequencias + 1) / (
    frequencias.sum() + vocab_size
)

perda_modelo = 0.0
perda_baseline = 0.0
acertos = 0
total = 0

with torch.no_grad():

    for x, y in loader_validacao:

        logits, _ = modelo(x)

        alvos = y.reshape(-1)
        previsoes = logits.reshape(-1, vocab_size)

        perda_modelo += F.cross_entropy(
            previsoes,
            alvos,
            reduction="sum"
        ).item()

        perda_baseline += (
            -torch.log(prob_baseline[alvos])
        ).sum().item()

        acertos += (
            previsoes.argmax(dim=-1) == alvos
        ).sum().item()

        total += alvos.numel()

# Calcular indicadores
entropia_modelo = perda_modelo / total
entropia_baseline = perda_baseline / total

perplexidade = math.exp(entropia_modelo)
perplexidade_baseline = math.exp(entropia_baseline)

acuracia = acertos / total * 100

print("\n--- AVALIACAO AERIS 2.0 ---")

print("Epoca do modelo:", checkpoint["epoca"])
print("Previsoes avaliadas:", total)

print("\nTRANSFORMER")
print("Entropia cruzada:", round(entropia_modelo, 4))
print("Perplexidade:", round(perplexidade, 4))
print("Acuracia:", round(acuracia, 2), "%")

print("\nREFERENCIA ESTATISTICA")
print("Entropia cruzada:", round(entropia_baseline, 4))
print(
    "Perplexidade:",
    round(perplexidade_baseline, 4)
)

print("\nCOMPARACAO")

if entropia_modelo < entropia_baseline:
    print("Transformer superou a referencia.")
else:
    print("Referencia superou o Transformer.")
