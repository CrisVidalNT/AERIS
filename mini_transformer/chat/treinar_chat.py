import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from modelo_chat import TransformerChat


# Configuracoes
PASTA = Path(__file__).resolve().parent
SEMENTE = 42

random.seed(SEMENTE)
torch.manual_seed(SEMENTE)

dados = json.loads(
    (PASTA / "dados_preparados.json").read_text(
        encoding="utf-8"
    )
)

vocabulario = dados["vocabulario"]
rotulos = dados["rotulos"]

char_para_id = {
    char: i
    for i, char in enumerate(vocabulario)
}

rotulo_para_id = {
    nome: i
    for i, nome in enumerate(rotulos)
}

COMPRIMENTO_MAXIMO = 96
BATCH_SIZE = 9
MAX_EPOCAS = 100
PACIENCIA = 20


# Converter perguntas em sequencias numericas
def codificar(texto):
    ids = [
        char_para_id.get(char, 1)
        for char in texto.lower().strip()[:COMPRIMENTO_MAXIMO]
    ]

    ids += [0] * (COMPRIMENTO_MAXIMO - len(ids))

    return ids


def criar_dataset(exemplos):
    entradas = torch.tensor(
        [codificar(item["texto"]) for item in exemplos],
        dtype=torch.long
    )

    saidas = torch.tensor(
        [rotulo_para_id[item["intencao"]] for item in exemplos],
        dtype=torch.long
    )

    return TensorDataset(entradas, saidas)


dataset_treino = criar_dataset(dados["treino"])
dataset_validacao = criar_dataset(dados["validacao"])

gerador = torch.Generator().manual_seed(SEMENTE)

loader_treino = DataLoader(
    dataset_treino,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=gerador
)

loader_validacao = DataLoader(
    dataset_validacao,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Criar modelo do zero
configuracao = {
    "vocab_size": len(vocabulario),
    "num_intencoes": len(rotulos),
    "dimensao": 32,
    "cabecas": 4,
    "camadas": 2,
    "comprimento_maximo": COMPRIMENTO_MAXIMO
}

modelo = TransformerChat(**configuracao)

criterio = nn.CrossEntropyLoss()

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=0.001,
    weight_decay=0.01
)


def avaliar(loader):
    modelo.eval()

    perda_total = 0.0
    acertos = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            logits = modelo(x)
            perda = criterio(logits, y)

            quantidade = len(y)

            perda_total += perda.item() * quantidade
            acertos += (
                logits.argmax(dim=1) == y
            ).sum().item()

            total += quantidade

    return perda_total / total, acertos / total


melhor_perda = float("inf")
melhor_epoca = 0
sem_melhora = 0

caminho_modelo = PASTA / "modelo_chat_treinado.pt"

print("\n--- TREINAMENTO DO CHAT AERIS ---")
print("Perguntas de treino:", len(dataset_treino))
print("Perguntas de validacao:", len(dataset_validacao))
print("Intencoes:", len(rotulos))

for epoca in range(1, MAX_EPOCAS + 1):

    modelo.train()

    perda_acumulada = 0.0
    acertos = 0
    total = 0

    for x, y in loader_treino:

        otimizador.zero_grad(set_to_none=True)

        logits = modelo(x)
        perda = criterio(logits, y)

        perda.backward()

        torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            max_norm=1.0
        )

        otimizador.step()

        quantidade = len(y)

        perda_acumulada += perda.item() * quantidade
        acertos += (
            logits.argmax(dim=1) == y
        ).sum().item()

        total += quantidade

    perda_treino = perda_acumulada / total
    acuracia_treino = acertos / total

    perda_val, acuracia_val = avaliar(
        loader_validacao
    )

    if perda_val < melhor_perda - 0.0001:
        melhor_perda = perda_val
        melhor_epoca = epoca
        sem_melhora = 0

        torch.save(
            {
                "modelo": modelo.state_dict(),
                "configuracao": configuracao,
                "vocabulario": vocabulario,
                "rotulos": rotulos,
                "epoca": epoca,
                "perda_validacao": perda_val
            },
            caminho_modelo
        )

    else:
        sem_melhora += 1

    if epoca == 1 or epoca % 10 == 0:
        print(
            f"Epoca {epoca:03d} | "
            f"Treino: {perda_treino:.4f} | "
            f"Acc treino: {acuracia_treino:.1%} | "
            f"Validacao: {perda_val:.4f} | "
            f"Acc val: {acuracia_val:.1%}"
        )

    if sem_melhora >= PACIENCIA:
        print("\nEarly stopping ativado.")
        break


print("\n--- TREINAMENTO FINALIZADO ---")
print("Melhor epoca:", melhor_epoca)
print("Melhor perda de validacao:", round(melhor_perda, 4))
print("Modelo salvo em:", caminho_modelo)
