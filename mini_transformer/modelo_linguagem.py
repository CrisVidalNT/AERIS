
import torch
import torch.nn as nn
import torch.nn.functional as F

from bloco_transformer import BlocoTransformer
from preparar_dados import loader_treino, caracteres


class MiniTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=16,
        num_heads=2,
        num_camadas=2,
        contexto=32
    ):
        super().__init__()

        self.contexto = contexto

        # Embeddings dos caracteres
        self.embedding_tokens = nn.Embedding(
            vocab_size, d_model
        )

        # Embeddings das posições
        self.embedding_posicoes = nn.Embedding(
            contexto, d_model
        )

        # Blocos Transformer
        self.blocos = nn.ModuleList([
            BlocoTransformer(
                d_model=d_model,
                num_heads=num_heads
            )
            for _ in range(num_camadas)
        ])

        # Normalização final
        self.norm_final = nn.LayerNorm(d_model)

        # Previsão do próximo token
        self.camada_saida = nn.Linear(
            d_model, vocab_size
        )

    def forward(self, tokens, alvos=None):

        B, T = tokens.shape

        if T > self.contexto:
            raise ValueError(
                "Sequência maior que o contexto máximo."
            )

        # Posições dos tokens
        posicoes = torch.arange(
            T, device=tokens.device
        )

        # Embeddings
        x = (
            self.embedding_tokens(tokens)
            + self.embedding_posicoes(posicoes)
        )

        # Passar pelos dois blocos
        for bloco in self.blocos:
            x, _ = bloco(x)

        # Normalização final
        x = self.norm_final(x)

        # Logits do vocabulário
        logits = self.camada_saida(x)

        perda = None

        if alvos is not None:
            perda = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                alvos.reshape(-1)
            )

        return logits, perda


# -------- TESTE DO MODELO --------

if __name__ == "__main__":

    torch.manual_seed(42)

    modelo = MiniTransformer(
        vocab_size=len(caracteres),
        d_model=16,
        num_heads=2,
        num_camadas=2,
        contexto=32
    )

    # Obter um lote de treinamento
    x, y = next(iter(loader_treino))

    # Executar o modelo
    logits, perda = modelo(x, y)

    print("\n--- MINI TRANSFORMER AERIS 2.0 ---")

    print("Entrada:", x.shape)
    print("Alvos:", y.shape)
    print("Logits:", logits.shape)

    # Contar parâmetros
    total = sum(
        p.numel() for p in modelo.parameters()
        if p.requires_grad
    )

    print("\nParâmetros treináveis:", total)

    print("Perda inicial:", perda.item())

    # Testar retropropagação
    perda.backward()

    gradientes_validos = all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in modelo.parameters()
        if p.requires_grad
    )

    print(
        "Gradientes calculados corretamente:",
        gradientes_validos
    )
