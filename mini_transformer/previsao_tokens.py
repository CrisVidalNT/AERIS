
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizacao import codificar, caracteres, id_para_char
from embeddings import entrada_transformer
from bloco_transformer import BlocoTransformer

torch.manual_seed(42)

# Configurações
dimensao = 16
tamanho_vocabulario = len(caracteres)

# Sequência de exemplo
texto = "AERIS"

tokens = torch.tensor(
    codificar(texto),
    dtype=torch.long
)

# Entrada: AERI
# Alvos:   ERIS
entrada = entrada_transformer[:-1].unsqueeze(0)
alvos = tokens[1:].unsqueeze(0)

# Nosso bloco Transformer
transformer = BlocoTransformer(
    d_model=dimensao,
    num_heads=2
)

# Camada de previsão dos tokens
camada_saida = nn.Linear(
    dimensao,
    tamanho_vocabulario
)

# Executar o Transformer
representacoes, pesos = transformer(entrada)

# Calcular os logits
logits = camada_saida(representacoes)

# Transformar logits em probabilidades
probabilidades = torch.softmax(logits, dim=-1)

# Calcular a função de perda
perda = F.cross_entropy(
    logits.reshape(-1, tamanho_vocabulario),
    alvos.reshape(-1)
)

print("\n--- PREVISAO DE TOKENS ---")

print("Entrada:", texto[:-1])
print("Alvos:", texto[1:])

print("\nFormato dos logits:", logits.shape)
print("Formato das probabilidades:", probabilidades.shape)

# Previsão feita após o último caractere de entrada
prob_ultimo = probabilidades[0, -1]

id_previsto = torch.argmax(prob_ultimo).item()
caractere_previsto = id_para_char[id_previsto]

print("\nProximo caractere previsto:", repr(caractere_previsto))
print("Caractere esperado:", repr(texto[-1]))

print("\nProbabilidade do caractere esperado:")
print(prob_ultimo[tokens[-1]].item())

print("\nEntropia cruzada:", perda.item())

# Verificar se as probabilidades somam 1
somas = probabilidades.sum(dim=-1)

print(
    "Probabilidades normalizadas:",
    torch.allclose(somas, torch.ones_like(somas))
)

