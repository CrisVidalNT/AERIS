
import torch
import torch.nn as nn

from multi_cabecas import MultiHeadAttention
from embeddings import entrada_transformer


class BlocoTransformer(nn.Module):

    def __init__(self, d_model=16, num_heads=2):
        super().__init__()

        # Normalização antes da atenção
        self.norm1 = nn.LayerNorm(d_model)

        # Atenção com múltiplas cabeças
        self.atencao = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads
        )

        # Normalização antes da rede Feed-Forward
        self.norm2 = nn.LayerNorm(d_model)

        # Rede Feed-Forward
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):

        # Atenção + conexão residual
        saida_atencao, pesos = self.atencao(
            self.norm1(x)
        )

        x = x + saida_atencao

        # Feed-Forward + conexão residual
        x = x + self.feed_forward(
            self.norm2(x)
        )

        return x, pesos


# -------- TESTE --------

torch.manual_seed(42)

modelo = BlocoTransformer(
    d_model=16,
    num_heads=2
)

# Adicionar a dimensão do lote
x = entrada_transformer.unsqueeze(0)

saida, pesos = modelo(x)

print("\n--- BLOCO TRANSFORMER DA AERIS ---")

print("Entrada:", x.shape)
print("Saída:", saida.shape)

print("Matriz de atenção:", pesos.shape)

# Contar parâmetros treináveis
total = sum(
    p.numel() for p in modelo.parameters()
    if p.requires_grad
)

print("Parâmetros treináveis:", total)

# Verificar se o bloco preserva as dimensões
print("Dimensões preservadas:", saida.shape == x.shape)

# Verificar se um token futuro altera os anteriores
x_modificado = x.detach().clone()
x_modificado[:, -1, :] += 10.0

with torch.no_grad():
    original, _ = modelo(x.detach())
    modificado, _ = modelo(x_modificado)

teste_causal = torch.allclose(
    original[:, :-1, :],
    modificado[:, :-1, :],
    atol=1e-6
)

print("Teste de causalidade:", teste_causal)
