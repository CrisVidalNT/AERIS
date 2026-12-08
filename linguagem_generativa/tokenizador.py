from pathlib import Path
import hashlib
import json

import torch


class TokenizadorCaracteres:

    def __init__(self, texto_treino):

        # Vocabulario construido apenas com o treino
        self.vocabulario = ["<UNK>"] + sorted(
            set(texto_treino)
        )

        self.stoi = {
            caractere: indice
            for indice, caractere
            in enumerate(self.vocabulario)
        }

        self.itos = {
            indice: caractere
            for caractere, indice
            in self.stoi.items()
        }

    def __len__(self):
        return len(self.vocabulario)

    def codificar(self, texto):

        return [
            self.stoi.get(caractere, 0)
            for caractere in texto
        ]

    def decodificar(self, tokens):

        return "".join(
            self.itos[int(token)]
            for token in tokens
        )


def carregar_gold(diretorio):

    diretorio = Path(diretorio)

    manifesto = json.loads(
        (diretorio / "manifesto.json")
        .read_text(encoding="utf-8-sig")
    )

    textos = {}

    for conjunto in ["treino", "validacao"]:

        caminho = diretorio / f"{conjunto}.txt"

        bruto = caminho.read_bytes()

        hash_atual = hashlib.sha256(
            bruto
        ).hexdigest()

        hash_esperado = manifesto[
            "conjuntos"
        ][conjunto]["sha256"]

        if hash_atual != hash_esperado:
            raise RuntimeError(
                f"Falha de integridade: {conjunto}"
            )

        textos[conjunto] = bruto.decode("utf-8")

    return textos, manifesto


def obter_batch(
    dados,
    contexto,
    batch_size,
    gerador=None
):

    if len(dados) <= contexto:
        raise ValueError("Corpus insuficiente")

    indices = torch.randint(
        0,
        len(dados) - contexto,
        (batch_size,),
        generator=gerador
    )

    sequencias = torch.stack([
        dados[i:i + contexto + 1]
        for i in indices.tolist()
    ])

    # X: caracteres de entrada
    X = sequencias[:, :-1]

    # Y: proximos caracteres
    Y = sequencias[:, 1:]

    return X, Y
