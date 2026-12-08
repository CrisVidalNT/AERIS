from pathlib import Path
from datetime import datetime

import json
import hashlib
import os
import sys
import time

import mlflow
import torch

from torch.nn.utils.rnn import pad_sequence
from modelo import ModeloLinguagem
from tokenizador import carregar_gold

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]

os.chdir(RAIZ)

GOLD = RAIZ / "data/linguagem/gold/versao_01"

CHECKPOINT = (
    RAIZ / "models/linguagem"
    / "experimento_20261208_112707_735588"
    / "melhor.pt"
)

PASSOS = 600
BATCH_SIZE = 8
LR = 0.0005
SEMENTE = 42

torch.manual_seed(SEMENTE)
torch.set_num_threads(4)

inicio = time.perf_counter()

# ======================================
# 1. CARREGAR O MODELO PRE-TREINADO
# ======================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

config = checkpoint["configuracao"]
vocabulario = checkpoint["vocabulario"]

stoi = {
    c: i for i, c in enumerate(vocabulario)
}

modelo = ModeloLinguagem(**config)

modelo.load_state_dict(checkpoint["modelo"])

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LR,
    weight_decay=0.01
)

def codificar(texto):
    return [
        stoi.get(c, 0)
        for c in texto
    ]

# ======================================
# 2. CORPUS INSTRUCIONAL DA GOLD
# ======================================

textos, manifesto = carregar_gold(GOLD)

assert (
    checkpoint["sha256_treino"]
    == manifesto["conjuntos"]["treino"]["sha256"]
)

registros = [
    json.loads(linha)
    for linha in (GOLD / "treino.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if linha.strip()
]

assert "\n\n".join(
    r["texto"] for r in registros
) == textos["treino"]

exemplos = []

for item in registros:

    if item.get("tipo") != "pergunta_resposta":
        continue

    texto = item["texto"]

    pergunta, resposta = texto.split(
        "\nResposta: ", 1
    )

    prefixo = pergunta + "\nResposta: "

    sequencia = prefixo + resposta + "\n"

    ids = codificar(sequencia)

    assert 0 not in ids
    assert len(ids) - 1 <= config["contexto"]

    tokens = torch.tensor(
        ids, dtype=torch.long
    )

    X = tokens[:-1]

    Y = tokens[1:].clone()

    # Ignora os alvos correspondentes
    # aos caracteres do prompt.
    # Cross-Entropy utiliza ignore_index=-100.

    Y[:len(prefixo) - 1] = -100

    exemplos.append((X, Y, prefixo, resposta))

assert exemplos

print("\n--- AERIS: FINE-TUNING ---")
print("Checkpoint de origem:", CHECKPOINT)
print("Passo de origem:", checkpoint["passo"])
print("Exemplos instrucionais:", len(exemplos))
print("Passos adicionais:", PASSOS)

# ======================================
# 3. CONSTRUCAO DOS BATCHES
# ======================================

def montar_batch(indices):

    X = pad_sequence(
        [exemplos[i][0] for i in indices],
        batch_first=True,
        padding_value=0
    )

    Y = pad_sequence(
        [exemplos[i][1] for i in indices],
        batch_first=True,
        padding_value=-100
    )

    return X, Y

# ======================================
# 4. AVALIACAO INSTRUCIONAL
# ======================================

@torch.no_grad()
def avaliar_instrucional():

    modelo.eval()

    soma_loss = 0.0
    acertos = 0
    total = 0

    for inicio_batch in range(
        0, len(exemplos), BATCH_SIZE
    ):

        indices = list(range(
            inicio_batch,
            min(
                inicio_batch + BATCH_SIZE,
                len(exemplos)
            )
        ))

        X, Y = montar_batch(indices)

        logits, loss = modelo(X, Y)

        mascara = Y != -100

        quantidade = mascara.sum().item()

        soma_loss += loss.item() * quantidade

        acertos += (
            (logits.argmax(dim=-1) == Y)
            & mascara
        ).sum().item()

        total += quantidade

    modelo.train()

    return soma_loss / total, acertos / total


@torch.no_grad()
def avaliar_validacao_historica():

    modelo.eval()

    tokens = torch.tensor(
        codificar(textos["validacao"]),
        dtype=torch.long
    )

    soma = 0.0
    total = 0

    for i in range(
        0, len(tokens) - 1, config["contexto"]
    ):

        trecho = tokens[
            i:i + config["contexto"] + 1
        ]

        X = trecho[:-1].unsqueeze(0)
        Y = trecho[1:].unsqueeze(0)

        _, loss = modelo(X, Y)

        soma += loss.item() * Y.numel()
        total += Y.numel()

    modelo.train()

    return soma / total

# ======================================
# 5. CHECKPOINT E MLFLOW
# ======================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"instrucional_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Fine_Tuning_Instrucional"
)

melhor_loss = float("inf")

with mlflow.start_run(
    run_name=f"instrucional_{identificador}"
) as run:

    mlflow.log_params({
        "checkpoint_origem": str(CHECKPOINT),
        "sha256_checkpoint_origem": hashlib.sha256(
            CHECKPOINT.read_bytes()
        ).hexdigest(),
        "sha256_treino": checkpoint["sha256_treino"],
        "passos_origem": checkpoint["passo"],
        "passos_adicionais": PASSOS,
        "learning_rate": LR,
        "batch_size": BATCH_SIZE,
        "semente": SEMENTE,
        "exemplos_instrucionais": len(exemplos),
        "loss_somente_resposta": True,
        "avaliacao_instrucional": "treino"
    })

    perda, acc = avaliar_instrucional()

    print(f"Loss instrucional inicial: {perda:.4f}")

    mlflow.log_metrics({
        "loss_instrucional_treino": perda,
        "acuracia_instrucional_treino": acc,
        "loss_validacao_historica":
            avaliar_validacao_historica()
    }, step=0)

    # ==================================
    # 6. FINE-TUNING
    # ==================================

    for passo in range(1, PASSOS + 1):

        indices = torch.randint(
            0, len(exemplos), (BATCH_SIZE,)
        ).tolist()

        X, Y = montar_batch(indices)

        otimizador.zero_grad()

        logits, loss = modelo(X, Y)

        if not torch.isfinite(loss):
            raise RuntimeError("Loss nao finita")

        loss.backward()

        norma = torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            1.0,
            error_if_nonfinite=True
        )

        otimizador.step()

        if passo % 10 == 0:

            mlflow.log_metrics({
                "loss_batch": loss.item(),
                "norma_gradientes": norma.item()
            }, step=passo)

        if passo == 1 or passo % 100 == 0:

            perda, acc = avaliar_instrucional()

            perda_historica = (
                avaliar_validacao_historica()
            )

            mlflow.log_metrics({
                "loss_instrucional_treino": perda,
                "acuracia_instrucional_treino": acc,
                "loss_validacao_historica":
                    perda_historica
            }, step=passo)

            print(
                f"Passo {passo}/{PASSOS}"
                f" | Loss instrucional: {perda:.4f}"
                f" | Acc treino: {acc:.2%}"
                f" | Loss val historica: "
                f"{perda_historica:.4f}",
                flush=True
            )

            if perda < melhor_loss:

                melhor_loss = perda

                destino = saida / "melhor.pt"
                temporario = saida / "melhor.pt.tmp"

                torch.save({
                    "modelo": modelo.state_dict(),
                    "otimizador": otimizador.state_dict(),
                    "configuracao": config,
                    "vocabulario": vocabulario,
                    "passo": passo,
                    "passos_pre_treinamento":
                        checkpoint["passo"],
                    "loss_validacao": perda_historica,
                    "loss_instrucional_treino": perda,
                    "acuracia_instrucional_treino": acc,
                    "sha256_treino":
                        checkpoint["sha256_treino"],
                    "checkpoint_origem": str(CHECKPOINT),
                    "tipo": "fine_tuning_instrucional"
                }, temporario)

                temporario.replace(destino)

    mlflow.log_artifact(str(saida / "melhor.pt"))

    mlflow.log_metric(
        "duracao_segundos",
        time.perf_counter() - inicio
    )

# ======================================
# 7. GERACAO TEXTUAL
# ======================================

melhor = torch.load(
    saida / "melhor.pt",
    map_location="cpu",
    weights_only=True
)

modelo.load_state_dict(melhor["modelo"])
modelo.eval()

@torch.no_grad()
def gerar(pergunta, limite=160):

    prompt = (
        f"Pergunta: {pergunta}\nResposta: "
    )

    tokens = torch.tensor(
        [codificar(prompt)],
        dtype=torch.long
    )

    resposta = []

    for _ in range(limite):

        logits, _ = modelo(
            tokens[:, -config["contexto"]:]
        )

        ultimo = logits[:, -1, :].clone()

        ultimo[:, 0] = float("-inf")

        proximo = ultimo.argmax(
            dim=-1, keepdim=True
        )

        caractere = vocabulario[proximo.item()]

        if caractere == "\n":
            break

        resposta.append(caractere)

        tokens = torch.cat(
            [tokens, proximo], dim=1
        )

    return "".join(resposta)


print("\n--- PERGUNTAS PRESENTES NO TREINO ---")

for pergunta in [
    "O que é PM2,5?",
    "O que é a AERIS?",
    "Como o vento influencia a poluição?",
    "O que é um embedding?"
]:

    print("\nPergunta:", pergunta)
    print("AERIS:", gerar(pergunta))


print("\n--- PERGUNTAS NOVAS ---")

for pergunta in [
    "O que são partículas finas?",
    "Qual é a influência do vento na qualidade do ar?",
    "Como a AERIS aprende?"
]:

    print("\nPergunta:", pergunta)
    print("AERIS:", gerar(pergunta))


print("\n--- FINE-TUNING FINALIZADO ---")
print("Melhor loss instrucional:", melhor_loss)
print("Checkpoint:", saida / "melhor.pt")
print("Duracao:", round(time.perf_counter() - inicio, 2))
