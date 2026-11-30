
import torch
import torch.nn as nn

from tokenizacao import codificar, caracteres

torch.manual_seed(42)

# Configurações do Mini Transformer
dimensao_embedding = 16
contexto_maximo = 32
tamanho_vocabulario = len(caracteres)

# Texto de teste
texto = "AERIS"

tokens = torch.tensor(
    codificar(texto),
    dtype=torch.long
)

# Embedding dos tokens
embedding_tokens = nn.Embedding(
    tamanho_vocabulario,
    dimensao_embedding
)

# Embedding das posições
embedding_posicoes = nn.Embedding(
    contexto_maximo,
    dimensao_embedding
)

# Posições dos caracteres
posicoes = torch.arange(len(tokens))

# Combinar tokens e posições
vetores_tokens = embedding_tokens(tokens)
vetores_posicoes = embedding_posicoes(posicoes)

entrada_transformer = vetores_tokens + vetores_posicoes

print("\n--- EMBEDDINGS DA AERIS ---")
print("Tokens:", tokens)
print("Formato dos embeddings:", vetores_tokens.shape)
print("Formato das posições:", vetores_posicoes.shape)
print("Entrada do Transformer:", entrada_transformer.shape)

print("\nVetor do primeiro token:")
print(entrada_transformer[0])
