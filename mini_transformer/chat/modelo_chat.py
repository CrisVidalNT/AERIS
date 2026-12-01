
import json
from pathlib import Path

import torch
from torch import nn


class AtencaoMultiplasCabecas(nn.Module):

    def __init__(self, dimensao=32, cabecas=4):
        super().__init__()

        assert dimensao % cabecas == 0

        self.cabecas = cabecas
        self.dim_cabeca = dimensao // cabecas

        self.qkv = nn.Linear(dimensao, 3 * dimensao)
        self.projecao = nn.Linear(dimensao, dimensao)

    def forward(self, x, mascara):

        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def separar_cabecas(tensor):
            return tensor.reshape(
                B, T, self.cabecas, self.dim_cabeca
            ).transpose(1, 2)

        q = separar_cabecas(q)
        k = separar_cabecas(k)
        v = separar_cabecas(v)

        energia = (q @ k.transpose(-2, -1))
        energia = energia / (self.dim_cabeca ** 0.5)

        # Ignorar tokens de preenchimento
        mascara_chaves = mascara[:, None, None, :]

        energia = energia.masked_fill(
            ~mascara_chaves, -1e9
        )

        pesos = torch.softmax(energia, dim=-1)

        saida = pesos @ v

        saida = saida.transpose(1, 2).reshape(B, T, C)

        return self.projecao(saida)


class BlocoClassificador(nn.Module):

    def __init__(self, dimensao=32, cabecas=4):
        super().__init__()

        self.norm1 = nn.LayerNorm(dimensao)
        self.atencao = AtencaoMultiplasCabecas(
            dimensao, cabecas
        )

        self.norm2 = nn.LayerNorm(dimensao)

        self.feedforward = nn.Sequential(
            nn.Linear(dimensao, 64),
            nn.GELU(),
            nn.Linear(64, dimensao)
        )

    def forward(self, x, mascara):

        x = x + self.atencao(self.norm1(x), mascara)
        x = x + self.feedforward(self.norm2(x))

        return x


class TransformerChat(nn.Module):

    def __init__(
        self,
        vocab_size,
        num_intencoes,
        dimensao=32,
        cabecas=4,
        camadas=2,
        comprimento_maximo=96
    ):
        super().__init__()

        self.comprimento_maximo = comprimento_maximo

        self.embedding = nn.Embedding(
            vocab_size, dimensao, padding_idx=0
        )

        self.posicoes = nn.Embedding(
            comprimento_maximo, dimensao
        )

        self.blocos = nn.ModuleList([
            BlocoClassificador(dimensao, cabecas)
            for _ in range(camadas)
        ])

        self.norm_final = nn.LayerNorm(dimensao)

        self.classificador = nn.Linear(
            dimensao, num_intencoes
        )

    def forward(self, ids):

        B, T = ids.shape

        if T > self.comprimento_maximo:
            raise ValueError("Pergunta muito longa.")

        mascara = ids != 0

        posicoes = torch.arange(
            T, device=ids.device
        ).unsqueeze(0)

        x = self.embedding(ids) + self.posicoes(posicoes)

        for bloco in self.blocos:
            x = bloco(x, mascara)

        x = self.norm_final(x)

        # Media apenas dos tokens reais
        mascara_float = mascara.unsqueeze(-1).float()

        soma = (x * mascara_float).sum(dim=1)

        quantidade = mascara_float.sum(dim=1).clamp(min=1)

        representacao = soma / quantidade

        return self.classificador(representacao)


if __name__ == "__main__":

    pasta = Path(__file__).resolve().parent

    dados = json.loads(
        (pasta / "dados_preparados.json").read_text(
            encoding="utf-8"
        )
    )

    vocabulario = dados["vocabulario"]
    rotulos = dados["rotulos"]

    char_para_id = {
        char: i for i, char in enumerate(vocabulario)
    }

    modelo = TransformerChat(
        vocab_size=len(vocabulario),
        num_intencoes=len(rotulos)
    )

    pergunta = "O que é PM2,5?"

    ids = [
        char_para_id.get(char, 1)
        for char in pergunta.lower()
    ]

    entrada = torch.tensor([ids], dtype=torch.long)

    saida = modelo(entrada)

    parametros = sum(
        p.numel() for p in modelo.parameters()
    )

    print("\n--- TRANSFORMER DO CHAT AERIS ---")
    print("Pergunta:", pergunta)
    print("Formato da entrada:", entrada.shape)
    print("Formato da saida:", saida.shape)
    print("Parametros treinaveis:", parametros)
    print("Numero de intencoes:", len(rotulos))
    print("Forward realizado:", torch.isfinite(saida).all().item())
