
import json
import random
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import mlflow

from modelo_chat import TransformerChat


# ==========================================
# CONFIGURACOES
# ==========================================

PASTA = Path(__file__).resolve().parent
PROJETO = PASTA.parent.parent

SEMENTE = 42
COMPRIMENTO_MAXIMO = 96
BATCH_SIZE = 9
MAX_EPOCAS = 100
PACIENCIA = 20
LEARNING_RATE = 0.001

random.seed(SEMENTE)
torch.manual_seed(SEMENTE)

PASTA_EXP = PASTA / "experimento_2"
PASTA_EXP.mkdir(exist_ok=True)

CAMINHO_DADOS = PASTA / "dados_preparados_exp2.json"

CAMINHO_MODELO = PASTA_EXP / "modelo_chat_exp2.pt"


# ==========================================
# CONFIGURACAO DO MLFLOW
# ==========================================

banco = PROJETO / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{banco.as_posix()}"
)

mlflow.set_experiment(
    "AERIS_Transformer_Chat"
)


# ==========================================
# CARREGAR OS DADOS
# ==========================================

dados = json.loads(
    CAMINHO_DADOS.read_text(encoding="utf-8")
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


def codificar(texto):

    ids = [
        char_para_id.get(c, 1)
        for c in texto.lower().strip()[:COMPRIMENTO_MAXIMO]
    ]

    ids += [0] * (COMPRIMENTO_MAXIMO - len(ids))

    return ids


def criar_dataset(exemplos):

    x = torch.tensor(
        [codificar(item["texto"]) for item in exemplos],
        dtype=torch.long
    )

    y = torch.tensor(
        [
            rotulo_para_id[item["intencao"]]
            for item in exemplos
        ],
        dtype=torch.long
    )

    return TensorDataset(x, y)


dataset_treino = criar_dataset(dados["treino"])
dataset_val = criar_dataset(dados["validacao"])

gerador = torch.Generator().manual_seed(SEMENTE)

loader_treino = DataLoader(
    dataset_treino,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=gerador
)

loader_val = DataLoader(
    dataset_val,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# TRANSFORMER PROPRIO
# ==========================================

configuracao = {
    "vocab_size": len(vocabulario),
    "num_intencoes": len(rotulos),
    "dimensao": 32,
    "cabecas": 4,
    "camadas": 2,
    "comprimento_maximo": COMPRIMENTO_MAXIMO
}

modelo = TransformerChat(**configuracao)

total_parametros = sum(
    p.numel() for p in modelo.parameters()
)

criterio = nn.CrossEntropyLoss()

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


# ==========================================
# VALIDACAO
# ==========================================

@torch.no_grad()
def avaliar(loader):

    modelo.eval()

    perda_total = 0.0
    acertos = 0
    total = 0

    for x, y in loader:

        logits = modelo(x)
        perda = criterio(logits, y)

        perda_total += perda.item() * len(y)

        acertos += (
            logits.argmax(dim=1) == y
        ).sum().item()

        total += len(y)

    return perda_total / total, acertos / total


# ==========================================
# TREINAMENTO RASTREADO PELO MLFLOW
# ==========================================

melhor_perda = float("inf")
melhor_epoca = 0
melhor_acuracia = 0
sem_melhora = 0

hash_dados = hashlib.sha256(
    CAMINHO_DADOS.read_bytes()
).hexdigest()

with mlflow.start_run(
    run_name="Chat_Exp2_Corpus_Ampliado"
) as run:

    # Registrar parametros do experimento

    mlflow.log_params({
        **configuracao,
        "semente": SEMENTE,
        "batch_size": BATCH_SIZE,
        "max_epocas": MAX_EPOCAS,
        "paciencia": PACIENCIA,
        "learning_rate": LEARNING_RATE,
        "otimizador": "AdamW",
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
        "parametros_treinaveis": total_parametros,
        "perguntas_treino": len(dataset_treino),
        "perguntas_validacao": len(dataset_val),
        "perguntas_teste": len(dados["teste"]),
        "dispositivo": "CPU",
        "hash_sha256_dados": hash_dados
    })

    mlflow.set_tags({
        "projeto": "AERIS 2.0",
        "arquitetura": "Transformer Encoder",
        "tarefa": "Classificacao de intencoes",
        "modelos_externos": "nenhum",
        "experimento": "corpus ampliado"
    })

    print("\n--- TREINAMENTO AERIS COM MLFLOW ---")
    print("Perguntas de treino:", len(dataset_treino))
    print("Parametros:", total_parametros)
    print("Run ID:", run.info.run_id)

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

            perda_acumulada += perda.item() * len(y)

            acertos += (
                logits.argmax(dim=1) == y
            ).sum().item()

            total += len(y)

        perda_treino = perda_acumulada / total
        acc_treino = acertos / total

        perda_val, acc_val = avaliar(loader_val)

        # Registrar metricas de cada epoca

        mlflow.log_metrics({
            "perda_treino": perda_treino,
            "acuracia_treino": acc_treino,
            "perda_validacao": perda_val,
            "acuracia_validacao": acc_val
        }, step=epoca)

        # Salvar o melhor modelo

        if perda_val < melhor_perda - 0.0001:

            melhor_perda = perda_val
            melhor_epoca = epoca
            melhor_acuracia = acc_val
            sem_melhora = 0

            torch.save({
                "modelo": modelo.state_dict(),
                "configuracao": configuracao,
                "vocabulario": vocabulario,
                "rotulos": rotulos,
                "epoca": epoca,
                "perda_validacao": perda_val
            }, CAMINHO_MODELO)

        else:

            sem_melhora += 1

        if epoca == 1 or epoca % 10 == 0:

            print(
                f"Epoca {epoca:03d} | "
                f"Treino: {perda_treino:.4f} | "
                f"Acc treino: {acc_treino:.1%} | "
                f"Validacao: {perda_val:.4f} | "
                f"Acc val: {acc_val:.1%}"
            )

        if sem_melhora >= PACIENCIA:

            print("\nEarly stopping ativado.")
            break

    # Registrar os resultados finais

    mlflow.log_metrics({
        "melhor_perda_validacao": melhor_perda,
        "melhor_epoca": melhor_epoca,
        "acuracia_melhor_checkpoint": melhor_acuracia,
        "epocas_executadas": epoca
    })

    # Registrar os artefatos

    mlflow.log_artifact(
        str(CAMINHO_MODELO),
        artifact_path="modelos"
    )

    mlflow.log_artifact(
        str(CAMINHO_DADOS),
        artifact_path="dados"
    )

    mlflow.log_artifact(
        str(PASTA / "modelo_chat.py"),
        artifact_path="codigo"
    )

    mlflow.log_artifact(
        str(Path(__file__).resolve()),
        artifact_path="codigo"
    )

    print("\n--- TREINAMENTO FINALIZADO ---")
    print("Melhor epoca:", melhor_epoca)
    print("Melhor perda:", round(melhor_perda, 4))
    print("Melhor acuracia:", f"{melhor_acuracia:.1%}")
    print("Modelo salvo:", CAMINHO_MODELO)
    print("Experimento registrado no MLflow!")
