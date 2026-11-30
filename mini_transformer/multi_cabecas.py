
import math
import torch
import torch.nn as nn

from embeddings import entrada_transformer


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model=16, num_heads=2):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Projeções de Query, Key e Value
        self.qkv = nn.Linear(d_model, 3 * d_model)

        # Projeção final
        self.projecao = nn.Linear(d_model, d_model)

    def forward(self, x):

        B, T, C = x.shape

        # Calcular Q, K e V
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # Separar em cabeças
        def separar(tensor):
            return tensor.view(
                B, T, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q = separar(q)
        k = separar(k)
        v = separar(v)

        # Atenção escalonada
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # Máscara causal
        mascara = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device),
            diagonal=1
        )

        scores = scores.masked_fill(mascara, float("-inf"))

        # Softmax
        pesos = torch.softmax(scores, dim=-1)

        # Atenção de cada cabeça
        saida = pesos @ v

        # Reunir as cabeças
        saida = saida.transpose(1, 2).contiguous()
        saida = saida.view(B, T, C)

        # Projeção final
        saida = self.projecao(saida)

        return saida, pesos


# -------- TESTE --------

torch.manual_seed(42)

modelo = MultiHeadAttention(
    d_model=16,
    num_heads=2
)

# Adicionar dimensão de lote
x = entrada_transformer.unsqueeze(0)

saida, pesos = modelo(x)

print("\n--- MULTI-HEAD ATTENTION ---")

print("Entrada:", x.shape)
print("Saída:", saida.shape)
print("Matriz de atenção:", pesos.shape)

print("\nCabeça 1:")
print(pesos[0, 0].detach())

print("\nCabeça 2:")
print(pesos[0, 1].detach())

# Verificar máscara causal nas duas cabeças
mascara = torch.triu(
    torch.ones(x.shape[1], x.shape[1], dtype=torch.bool),
    diagonal=1
)

teste = torch.all(pesos[:, :, mascara] == 0)
print("\nMáscara causal correta:", teste.item())
