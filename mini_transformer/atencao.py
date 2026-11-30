
import math
import torch
import torch.nn as nn

from embeddings import entrada_transformer

# Reutilizar os embeddings da etapa anterior
X = entrada_transformer

# Dimensão dos embeddings
dimensao = X.shape[-1]

# Inicializar as projeções
torch.manual_seed(42)

W_q = nn.Linear(dimensao, dimensao, bias=False)
W_k = nn.Linear(dimensao, dimensao, bias=False)
W_v = nn.Linear(dimensao, dimensao, bias=False)

# Calcular Query, Key e Value
Q = W_q(X)
K = W_k(X)
V = W_v(X)

# Produto escalar escalonado
scores = Q @ K.T / math.sqrt(dimensao)

# Criar máscara causal
tamanho = X.shape[0]

mascara = torch.triu(
    torch.ones(tamanho, tamanho, dtype=torch.bool),
    diagonal=1
)

# Bloquear acesso aos tokens futuros
scores = scores.masked_fill(mascara, float("-inf"))

# Calcular os pesos da atenção
pesos = torch.softmax(scores, dim=-1)

# Combinar as informações
saida = pesos @ V

# Mostrar resultados
torch.set_printoptions(precision=3, sci_mode=False)

print("\n--- SELF-ATTENTION DA AERIS ---")
print("Query:", Q.shape)
print("Key:", K.shape)
print("Value:", V.shape)

print("\nMatriz de atenção:")
print(pesos.detach())

print("\nFormato da saída:", saida.shape)

# Verificar a máscara causal
bloqueio_correto = torch.all(pesos[mascara] == 0)
print("Máscara causal correta:", bloqueio_correto.item())
