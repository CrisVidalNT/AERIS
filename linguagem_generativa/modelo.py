import math

import torch
from torch import nn
from torch.nn import functional as F


class AtencaoCausal(nn.Module):

    def __init__(
        self, d_model, num_heads,
        contexto, dropout
    ):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Matrizes de projecao aprendidas
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        self.projecao = nn.Linear(
            d_model, d_model
        )

        self.dropout = nn.Dropout(dropout)

        # Mascara triangular causal
        self.register_buffer(
            "mascara",
            torch.triu(
                torch.ones(
                    contexto,
                    contexto,
                    dtype=torch.bool
                ),
                diagonal=1
            ),
            persistent=False
        )

    def forward(self, x, inspecionar=False):

        B, T, C = x.shape

        # 1. Query, Key e Value

        Q = self.Wq(x).reshape(
            B, T, self.num_heads, self.d_head
        ).transpose(1, 2)

        K = self.Wk(x).reshape(
            B, T, self.num_heads, self.d_head
        ).transpose(1, 2)

        V = self.Wv(x).reshape(
            B, T, self.num_heads, self.d_head
        ).transpose(1, 2)

        # 2. Compatibilidade QK transposto

        scores_brutos = Q @ K.transpose(-2, -1)

        # 3. Escalonamento

        scores = scores_brutos / math.sqrt(
            self.d_head
        )

        # 4. Mascara causal

        scores_mascarados = scores.masked_fill(
            self.mascara[:T, :T],
            float("-inf")
        )

        # 5. Softmax

        pesos = F.softmax(
            scores_mascarados, dim=-1
        )

        # 6. Combinacao dos Values

        pesos_aplicados = self.dropout(pesos)

        contexto = pesos_aplicados @ V

        # 7. Concatenacao das cabecas

        concatenado = contexto.transpose(
            1, 2
        ).contiguous().reshape(B, T, C)

        # 8. Projecao de saida

        saida = self.projecao(concatenado)

        detalhes = None

        if inspecionar:

            detalhes = {
                "Q": Q,
                "K": K,
                "V": V,
                "scores_brutos": scores_brutos,
                "scores_escalonados": scores,
                "scores_mascarados": scores_mascarados,
                "pesos": pesos,
                "pesos_aplicados": pesos_aplicados,
                "contexto_por_cabeca": contexto,
                "concatenado": concatenado,
                "saida": saida
            }

        return saida, detalhes


class BlocoTransformer(nn.Module):

    def __init__(
        self, d_model, num_heads,
        contexto, dropout
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)

        self.atencao = AtencaoCausal(
            d_model,
            num_heads,
            contexto,
            dropout
        )

        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        saida_atencao, _ = self.atencao(
            self.norm1(x)
        )

        # Conexoes residuais

        x = x + saida_atencao

        x = x + self.feed_forward(
            self.norm2(x)
        )

        return x


class ModeloLinguagem(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=64,
        num_heads=4,
        num_camadas=2,
        contexto=256,
        dropout=0.1
    ):
        super().__init__()

        self.contexto = contexto

        # Embeddings de tokens

        self.embedding_tokens = nn.Embedding(
            vocab_size, d_model
        )

        # Embeddings posicionais

        self.embedding_posicoes = nn.Embedding(
            contexto, d_model
        )

        self.blocos = nn.ModuleList([
            BlocoTransformer(
                d_model,
                num_heads,
                contexto,
                dropout
            )
            for _ in range(num_camadas)
        ])

        self.norm_final = nn.LayerNorm(d_model)

        self.camada_saida = nn.Linear(
            d_model, vocab_size
        )

    def forward(self, tokens, alvos=None):

        B, T = tokens.shape

        if T > self.contexto:
            raise ValueError("Contexto excedido")

        posicoes = torch.arange(
            T, device=tokens.device
        )

        # Token embedding + positional embedding

        x = (
            self.embedding_tokens(tokens)
            + self.embedding_posicoes(posicoes)
        )

        for bloco in self.blocos:
            x = bloco(x)

        x = self.norm_final(x)

        # Logits

        logits = self.camada_saida(x)

        loss = None

        if alvos is not None:

            # Cross-Entropy Loss

            loss = F.cross_entropy(
                logits.reshape(
                    -1, logits.size(-1)
                ),
                alvos.reshape(-1)
            )

        return logits, loss
