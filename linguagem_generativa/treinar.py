from pathlib import Path
from datetime import datetime

import argparse
import csv
import json
import math
import os
import sys
import time

import mlflow
import torch

from modelo import ModeloLinguagem
from tokenizador import (
    TokenizadorCaracteres,
    carregar_gold,
    obter_batch
)

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]

GOLD = RAIZ / "data/linguagem/gold/versao_01"

SEMENTE = 42
CONTEXTO = 256
BATCH_SIZE = 4
LEARNING_RATE = 0.0003

parser = argparse.ArgumentParser()

parser.add_argument(
    "--passos",
    type=int,
    default=300
)

args = parser.parse_args()

PASSOS = args.passos

assert PASSOS > 0

os.chdir(RAIZ)

torch.manual_seed(SEMENTE)

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)

gerador = torch.Generator()
gerador.manual_seed(SEMENTE)

# ==========================================
# 1. DADOS E TOKENIZACAO
# ==========================================

textos, manifesto_gold = carregar_gold(GOLD)

tokenizador = TokenizadorCaracteres(
    textos["treino"]
)

treino = torch.tensor(
    tokenizador.codificar(textos["treino"]),
    dtype=torch.long
)

validacao = torch.tensor(
    tokenizador.codificar(textos["validacao"]),
    dtype=torch.long
)

assert len(treino) > CONTEXTO
assert len(validacao) > 1

CONFIG = {
    "vocab_size": len(tokenizador),
    "d_model": 64,
    "num_heads": 4,
    "num_camadas": 2,
    "contexto": CONTEXTO,
    "dropout": 0.1
}

unk_validacao = int(
    (validacao == 0).sum().item()
)

# ==========================================
# 2. MODELO E OTIMIZADOR
# ==========================================

modelo = ModeloLinguagem(**CONFIG)

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

parametros = sum(
    p.numel() for p in modelo.parameters()
)

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem"
    / f"experimento_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

manifesto = {
    "configuracao": CONFIG,
    "semente": SEMENTE,
    "passos": PASSOS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "parametros": parametros,
    "caracteres_treino": len(treino),
    "caracteres_validacao": len(validacao),
    "tokens_desconhecidos_validacao": unk_validacao,
    "versao_corpus": "01",
    "versao_torch": str(torch.__version__),
    "dados_gold": manifesto_gold
}

(saida / "manifesto.json").write_text(
    json.dumps(
        manifesto,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(saida / "vocabulario.json").write_text(
    json.dumps(
        tokenizador.vocabulario,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n--- AERIS GENERATIVA ---")
print("Dispositivo: CPU")
print("Threads:", torch.get_num_threads())
print("Parametros:", parametros)
print("Vocabulario:", len(tokenizador))
print("Caracteres treino:", len(treino))
print("Caracteres validacao:", len(validacao))
print("UNK validacao:", unk_validacao)
print("Contexto:", CONTEXTO)
print("Pasta:", saida)

# ==========================================
# 3. VALIDACAO
# ==========================================

@torch.no_grad()
def avaliar():

    modelo.eval()

    soma_loss = 0.0
    acertos = 0
    total = 0

    for i in range(
        0, len(validacao) - 1, CONTEXTO
    ):

        trecho = validacao[
            i:i + CONTEXTO + 1
        ]

        X = trecho[:-1].unsqueeze(0)
        Y = trecho[1:].unsqueeze(0)

        logits, loss = modelo(X, Y)

        soma_loss += loss.item() * Y.numel()

        acertos += (
            logits.argmax(dim=-1) == Y
        ).sum().item()

        total += Y.numel()

    perda = soma_loss / total

    modelo.train()

    return (
        perda,
        math.exp(perda),
        acertos / total
    )


# ==========================================
# 4. CHECKPOINTS
# ==========================================

def salvar(nome, passo, perda):

    checkpoint = {
        "modelo": modelo.state_dict(),
        "otimizador": otimizador.state_dict(),
        "configuracao": CONFIG,
        "vocabulario": tokenizador.vocabulario,
        "passo": passo,
        "loss_validacao": perda,
        "semente": SEMENTE,
        "rng_torch": torch.get_rng_state(),
        "rng_batches": gerador.get_state(),
        "sha256_treino": manifesto_gold[
            "conjuntos"
        ]["treino"]["sha256"]
    }

    temporario = saida / (nome + ".tmp")

    torch.save(checkpoint, temporario)

    temporario.replace(saida / nome)


# ==========================================
# 5. MLFLOW
# ==========================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Transformer_Generativo"
)

melhor_loss = float("inf")
loss_acumulada = []

inicio = time.perf_counter()

with mlflow.start_run(
    run_name=f"decoder_{identificador}"
) as run:

    mlflow.log_params({
        **CONFIG,
        "semente": SEMENTE,
        "passos": PASSOS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.01,
        "parametros": parametros,
        "caracteres_treino": len(treino),
        "caracteres_validacao": len(validacao),
        "unk_validacao": unk_validacao,
        "versao_corpus": "01",
        "tokenizacao": "caracteres",
        "otimizador": "AdamW",
        "funcao_perda": "CrossEntropyLoss",
        "dispositivo": "CPU",
        "sha256_treino": manifesto_gold[
            "conjuntos"
        ]["treino"]["sha256"]
    })

    print("\nMLflow Run ID:", run.info.run_id)

    with (saida / "historico.csv").open(
        "w", encoding="utf-8", newline=""
    ) as arquivo:

        escritor = csv.writer(arquivo)

        escritor.writerow([
            "passo",
            "loss_treino",
            "loss_validacao",
            "perplexidade",
            "acuracia_validacao"
        ])

        inicial, ppl, acc = avaliar()

        mlflow.log_metrics({
            "loss_validacao": inicial,
            "perplexidade_validacao": ppl,
            "acuracia_validacao": acc
        }, step=0)

        escritor.writerow([
            0, "", inicial, ppl, acc
        ])

        arquivo.flush()

        print(f"\nLoss inicial: {inicial:.4f}")

        # ==================================
        # 6. CICLO DE TREINAMENTO
        # ==================================

        for passo in range(1, PASSOS + 1):

            X, Y = obter_batch(
                treino,
                CONTEXTO,
                BATCH_SIZE,
                gerador
            )

            # Limpeza dos gradientes

            otimizador.zero_grad()

            # Forward pass e Cross-Entropy

            logits, loss = modelo(X, Y)

            if not torch.isfinite(loss):
                raise RuntimeError("Loss nao finita")

            # Backpropagation

            loss.backward()

            # Controle dos gradientes

            norma = torch.nn.utils.clip_grad_norm_(
                modelo.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True
            )

            # Atualizacao dos parametros

            otimizador.step()

            loss_acumulada.append(loss.item())

            mlflow.log_metrics({
                "loss_batch": loss.item(),
                "norma_gradientes": norma.item()
            }, step=passo)

            if passo % 10 == 0:

                print(
                    f"Passo {passo}/{PASSOS} "
                    f"| Loss: {loss.item():.4f}",
                    flush=True
                )

            if (
                passo == 1
                or passo % 50 == 0
                or passo == PASSOS
            ):

                perda, ppl, acc = avaliar()

                media = (
                    sum(loss_acumulada)
                    / len(loss_acumulada)
                )

                loss_acumulada.clear()

                escritor.writerow([
                    passo, media,
                    perda, ppl, acc
                ])

                arquivo.flush()

                mlflow.log_metrics({
                    "loss_treino_media": media,
                    "loss_validacao": perda,
                    "perplexidade_validacao": ppl,
                    "acuracia_validacao": acc
                }, step=passo)

                print(
                    f"\nVALIDACAO | Passo {passo}"
                    f" | Loss: {perda:.4f}"
                    f" | PPL: {ppl:.4f}"
                    f" | Acc: {acc:.2%}"
                )

                salvar(
                    "ultimo.pt", passo, perda
                )

                if perda < melhor_loss:

                    melhor_loss = perda

                    salvar(
                        "melhor.pt",
                        passo,
                        perda
                    )

                    print(
                        "Melhor checkpoint salvo."
                    )

    checkpoint = torch.load(
        saida / "melhor.pt",
        map_location="cpu",
        weights_only=True
    )

    duracao = time.perf_counter() - inicio

    resultado = {
        "mlflow_run_id": run.info.run_id,
        "melhor_passo": checkpoint["passo"],
        "melhor_loss": melhor_loss,
        "loss_inicial": inicial,
        "duracao_segundos": duracao
    }

    (saida / "resultado.json").write_text(
        json.dumps(resultado, indent=2),
        encoding="utf-8"
    )

    mlflow.log_metrics({
        "melhor_loss_validacao": melhor_loss,
        "melhor_passo": checkpoint["passo"],
        "duracao_segundos": duracao
    })

    mlflow.log_artifacts(str(saida))

print("\n--- TREINAMENTO FINALIZADO ---")
print("Melhor passo:", checkpoint["passo"])
print("Loss inicial:", inicial)
print("Melhor loss:", melhor_loss)
print("Duracao em segundos:", round(duracao, 2))
print("Arquivos:", saida)
