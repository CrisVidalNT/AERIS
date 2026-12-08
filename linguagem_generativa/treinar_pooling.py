from pathlib import Path
from datetime import datetime

import hashlib
import json
import os
import time

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F

from inferencia_conceitual import (
    AerisGenerativa,
    CHECKPOINT
)

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

SEMENTE = 42
EPOCAS = 300
LR = 0.003
PACIENCIA = 15

torch.manual_seed(SEMENTE)
torch.set_num_threads(4)

inicio = time.perf_counter()

# =====================================
# 1. CARREGAR E CONGELAR O DECODER
# =====================================

aeris = AerisGenerativa()

decoder = aeris.modelo

decoder.eval()

for parametro in decoder.parameters():
    parametro.requires_grad_(False)

assert not any(
    p.requires_grad
    for p in decoder.parameters()
)

classes = {
    c: i for i, c in enumerate(aeris.conceitos)
}

# =====================================
# 2. CORPUS VERSIONADO
# =====================================

pasta = (
    RAIZ / "data/linguagem/gold"
    / "versao_03_conceitual"
)

def carregar(nome):

    bruto = (
        pasta / f"{nome}.jsonl"
    ).read_bytes()

    esperado = aeris.checkpoint[
        "hashes_corpus"
    ][nome]["sha256"]

    assert hashlib.sha256(
        bruto
    ).hexdigest() == esperado

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = carregar("treino")
validacao = carregar("validacao")

assert len(treino) == 288
assert len(validacao) == 24

# Nao carregar o teste v03.
# Ele ja foi utilizado anteriormente.

# =====================================
# 3. REPRESENTACOES CONTEXTUALIZADAS
# =====================================

@torch.no_grad()
def representar(perguntas):

    tokens = torch.tensor(
        [
            aeris.montar_prompt(p)
            for p in perguntas
        ],
        dtype=torch.long
    )

    posicoes = torch.arange(
        tokens.size(1)
    )

    # Embeddings treinados

    x = (
        decoder.embedding_tokens(tokens)
        + decoder.embedding_posicoes(posicoes)
    )

    # Blocos Transformer congelados

    for bloco in decoder.blocos:

        x = bloco(x)

    h = decoder.norm_final(x)

    # Exclui padding, separador e espacos
    # da media das representacoes.

    mascara = (
        (tokens != aeris.stoi["<PAD>"])
        & (tokens != aeris.stoi["<SEP>"])
    )

    for i, token in enumerate(
        aeris.vocabulario
    ):

        if token.isspace():

            mascara = mascara & (tokens != i)

    mascara = mascara.unsqueeze(-1).float()

    soma = (h * mascara).sum(dim=1)

    quantidade = mascara.sum(
        dim=1
    ).clamp_min(1.0)

    # Masked mean pooling

    representacoes = soma / quantidade

    return representacoes


def preparar(registros):

    vetores = []
    alvos = []

    for i in range(0, len(registros), 32):

        grupo = registros[i:i+32]

        vetores.append(
            representar([
                r["pergunta"] for r in grupo
            ])
        )

        alvos.extend(
            classes[r["conceito"]]
            for r in grupo
        )

    return (
        torch.cat(vetores, dim=0),
        torch.tensor(alvos, dtype=torch.long)
    )


X_treino, Y_treino = preparar(treino)
X_val, Y_val = preparar(validacao)

# =====================================
# 4. NOVA CABECA CONCEITUAL
# =====================================

cabeca = nn.Sequential(
    nn.Dropout(0.20),
    nn.Linear(
        aeris.config["d_model"],
        len(aeris.conceitos)
    )
)

otimizador = torch.optim.AdamW(
    cabeca.parameters(),
    lr=LR,
    weight_decay=0.05
)

parametros = sum(
    p.numel()
    for p in cabeca.parameters()
)

print("\n--- AERIS: MASKED MEAN POOLING ---")
print("Treino:", X_treino.shape)
print("Validacao:", X_val.shape)
print("Parametros treinaveis:", parametros)
print("Decoder congelado: OK")

# =====================================
# 5. VALIDACAO CONCEITUAL
# =====================================

@torch.no_grad()
def avaliar(X, Y):

    cabeca.eval()

    logits = cabeca(X)

    loss = F.cross_entropy(
        logits, Y
    ).item()

    acertos = (
        logits.argmax(dim=-1) == Y
    ).sum().item()

    return loss, acertos


identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"pooling_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Representacao_Conceitual"
)

melhor = (-1, float("-inf"))
melhor_epoca = 0
sem_melhoria = 0
historico = []

sha_origem = hashlib.sha256(
    CHECKPOINT.read_bytes()
).hexdigest()

# =====================================
# 6. TREINAMENTO DA CABECA
# =====================================

with mlflow.start_run(
    run_name=f"pooling_{identificador}"
) as run:

    mlflow.log_params({
        "checkpoint_origem": str(CHECKPOINT),
        "sha256_checkpoint_origem": sha_origem,
        "decoder_congelado": True,
        "parametros_treinaveis": parametros,
        "pooling": "masked_mean",
        "dropout": 0.20,
        "weight_decay": 0.05,
        "label_smoothing": 0.05,
        "learning_rate": LR,
        "epocas_maximas": EPOCAS,
        "semente": SEMENTE,
        "corpus": "versao_03_conceitual",
        "sha256_treino": aeris.checkpoint[
            "hashes_corpus"
        ]["treino"]["sha256"],
        "sha256_validacao": aeris.checkpoint[
            "hashes_corpus"
        ]["validacao"]["sha256"]
    })

    for epoca in range(1, EPOCAS + 1):

        cabeca.train()

        otimizador.zero_grad()

        logits = cabeca(X_treino)

        loss = F.cross_entropy(
            logits,
            Y_treino,
            label_smoothing=0.05
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Loss nao finita")

        loss.backward()
        otimizador.step()

        if epoca == 1 or epoca % 5 == 0:

            lt, at = avaliar(
                X_treino, Y_treino
            )

            lv, av = avaliar(
                X_val, Y_val
            )

            metricas = {
                "loss_treino": lt,
                "loss_validacao": lv,
                "acc_treino": at / len(treino),
                "acc_validacao": av / len(validacao),
                "conceitos_corretos": av
            }

            historico.append({
                "epoca": epoca,
                **metricas
            })

            mlflow.log_metrics(
                metricas, step=epoca
            )

            print(
                f"Epoca {epoca}/{EPOCAS}"
                f" | Loss treino: {lt:.4f}"
                f" | Loss val: {lv:.4f}"
                f" | Acc treino: {at/len(treino):.2%}"
                f" | Validacao: {av}/24",
                flush=True
            )

            criterio = (av, -lv)

            if criterio > melhor:

                melhor = criterio
                melhor_epoca = epoca
                sem_melhoria = 0

                torch.save({
                    "cabeca": cabeca.state_dict(),
                    "epoca": epoca,
                    "conceitos": aeris.conceitos,
                    "tipo": "masked_mean_pooling",
                    "checkpoint_decoder": str(CHECKPOINT),
                    "sha256_decoder": sha_origem,
                    "metricas": metricas
                }, saida / "melhor.pt.tmp")

                (saida / "melhor.pt.tmp").replace(
                    saida / "melhor.pt"
                )

            else:

                sem_melhoria += 1

                if sem_melhoria >= PACIENCIA:

                    print("Early stopping.")
                    break

    # =================================
    # 7. CARREGAR A MELHOR CABECA
    # =================================

    checkpoint = torch.load(
        saida / "melhor.pt",
        map_location="cpu",
        weights_only=True
    )

    cabeca.load_state_dict(
        checkpoint["cabeca"]
    )

    cabeca.eval()

    # =================================
    # 8. GERACAO AUTORREGRESSIVA
    # =================================

    @torch.no_grad()
    def gerar(pergunta):

        vetor = representar([pergunta])

        logits = cabeca(vetor)

        probs = torch.softmax(
            logits, dim=-1
        )

        classe = probs.argmax(
            dim=-1
        ).item()

        conceito = aeris.conceitos[classe]

        # O conceito e previsto pela nova
        # camada neural, nao pelo gabarito.

        ids = aeris.montar_prompt(pergunta)

        ids.append(aeris.stoi[conceito])

        tokens = torch.tensor(
            [ids], dtype=torch.long
        )

        resposta = []

        proibidos = [
            aeris.stoi["<PAD>"],
            aeris.stoi["<UNK>"],
            aeris.stoi["<SEP>"]
        ] + aeris.ids_conceitos.tolist()

        eos = aeris.stoi["<EOS>"]

        while tokens.size(1) <= aeris.contexto:

            logits, _ = decoder(tokens)

            ultimo = logits[:, -1, :].clone()

            ultimo[:, proibidos] = float("-inf")

            proximo = ultimo.argmax(
                dim=-1, keepdim=True
            )

            token = proximo.item()

            if token == eos:
                break

            resposta.append(
                aeris.vocabulario[token]
            )

            tokens = torch.cat(
                [tokens, proximo], dim=1
            )

        return {
            "conceito": conceito,
            "resposta": "".join(resposta).strip(),
            "probabilidade": probs[0, classe].item()
        }

    # =================================
    # 9. VALIDACAO DA GERACAO REAL
    # =================================

    resultados = []

    print("\n--- VALIDACAO DA GERACAO ---")

    for item in validacao:

        previsao = gerar(
            item["pergunta"]
        )

        conceito_correto = (
            previsao["conceito"]
            == item["conceito"]
        )

        exata = (
            previsao["resposta"]
            == item["resposta"].strip()
        )

        resultados.append({
            "pergunta": item["pergunta"],
            "esperada": item["resposta"],
            "conceito_esperado": item["conceito"],
            **previsao,
            "conceito_correto": conceito_correto,
            "exata": exata
        })

        print("\nPergunta:", item["pergunta"])
        print("AERIS:", previsao["resposta"])
        print("Esperada:", item["resposta"])
        print("Conceito correto:", conceito_correto)
        print("Resposta exata:", exata)

    conceitos_corretos = sum(
        r["conceito_correto"]
        for r in resultados
    )

    respostas_exatas = sum(
        r["exata"] for r in resultados
    )

    # Confirma que o arquivo original
    # permaneceu inalterado.

    assert hashlib.sha256(
        CHECKPOINT.read_bytes()
    ).hexdigest() == sha_origem

    resumo = {
        "mlflow_run_id": run.info.run_id,
        "melhor_epoca": melhor_epoca,
        "epocas_executadas": epoca,
        "parametros_treinaveis": parametros,
        "conceitos_corretos": conceitos_corretos,
        "respostas_exatas": respostas_exatas,
        "perguntas_validacao": len(validacao),
        "acuracia_conceitual":
            conceitos_corretos / len(validacao),
        "taxa_respostas_exatas":
            respostas_exatas / len(validacao),
        "duracao_segundos":
            time.perf_counter() - inicio,
        "decoder_original_preservado": True
    }

    for nome, conteudo in [
        ("historico.json", historico),
        ("resultado.json", resumo),
        ("respostas_validacao.json", resultados)
    ]:

        (saida / nome).write_text(
            json.dumps(
                conteudo,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    mlflow.log_metrics({
        "melhor_epoca": melhor_epoca,
        "conceitos_corretos_final": conceitos_corretos,
        "respostas_exatas_final": respostas_exatas,
        "taxa_respostas_exatas":
            respostas_exatas / len(validacao)
    })

    mlflow.log_artifacts(str(saida))

print("\n--- TREINAMENTO FINALIZADO ---")

for chave, valor in resumo.items():
    print(chave, ":", valor)

print("Checkpoint:", saida / "melhor.pt")
