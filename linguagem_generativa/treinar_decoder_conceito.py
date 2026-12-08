from pathlib import Path
from datetime import datetime

import hashlib
import json
import os
import time

import torch
import mlflow

from torch.nn.utils.rnn import pad_sequence

from inferencia_combinada import (
    AerisCombinada,
    CHECKPOINT_LEXICAL
)

from inferencia_conceitual import CHECKPOINT

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

torch.manual_seed(42)
torch.set_num_threads(4)

PASSOS = 200
LR = 0.0002

inicio = time.perf_counter()

# =====================================
# 1. MODELOS EXISTENTES
# =====================================

combinada = AerisCombinada()

aeris = combinada.aeris
modelo = aeris.modelo

def sha256(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()

sha_decoder = sha256(CHECKPOINT)
sha_lexical = sha256(CHECKPOINT_LEXICAL)

PASTA = (
    RAIZ / "data/linguagem/gold"
    / "versao_03_conceitual"
)

def carregar(nome):

    bruto = (PASTA / f"{nome}.jsonl").read_bytes()

    assert hashlib.sha256(bruto).hexdigest() == (
        aeris.checkpoint["hashes_corpus"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = carregar("treino")
validacao = carregar("validacao")

# =====================================
# 2. RESPOSTAS CANONICAS DE TREINO
# =====================================

respostas = {}

for item in treino:

    conceito = item["conceito"]
    resposta = item["resposta"]

    if conceito in respostas:

        assert respostas[conceito] == resposta

    respostas[conceito] = resposta

assert len(respostas) == 24

conceitos = aeris.conceitos

PAD = aeris.stoi["<PAD>"]
SEP = aeris.stoi["<SEP>"]
EOS = aeris.stoi["<EOS>"]
UNK = aeris.stoi["<UNK>"]

def montar_prefixo(conceito):

    return (
        [PAD] * (aeris.largura - 1)
        + [SEP]
        + [aeris.stoi[conceito]]
    )

# =====================================
# 3. PREPARACAO DO TREINAMENTO
# =====================================

entradas = []
alvos = []

for conceito in conceitos:

    prefixo = montar_prefixo(conceito)

    resposta = aeris.codificar(
        respostas[conceito]
    )

    assert UNK not in resposta

    ids = prefixo + resposta + [EOS]

    assert len(ids) - 1 <= aeris.contexto

    tokens = torch.tensor(
        ids, dtype=torch.long
    )

    X = tokens[:-1]

    Y = tokens[1:].clone()

    # Calcula a loss somente na resposta.
    Y[:len(prefixo) - 1] = -100

    entradas.append(X)
    alvos.append(Y)

X = pad_sequence(
    entradas,
    batch_first=True,
    padding_value=PAD
)

Y = pad_sequence(
    alvos,
    batch_first=True,
    padding_value=-100
)

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LR,
    weight_decay=0.01
)

# =====================================
# 4. GERACAO CONDICIONADA
# =====================================

@torch.no_grad()
def gerar_lote(lista_conceitos):

    modelo.eval()

    tokens = torch.tensor(
        [
            montar_prefixo(c)
            for c in lista_conceitos
        ],
        dtype=torch.long
    )

    respostas_geradas = [
        [] for _ in lista_conceitos
    ]

    encerradas = torch.zeros(
        len(lista_conceitos),
        dtype=torch.bool
    )

    proibidos = (
        [PAD, UNK, SEP]
        + aeris.ids_conceitos.tolist()
    )

    while tokens.size(1) <= aeris.contexto:

        logits, _ = modelo(tokens)

        ultimo = logits[:, -1, :].clone()

        ultimo[:, proibidos] = float("-inf")

        proximo = ultimo.argmax(dim=-1)

        proximo[encerradas] = EOS

        for i, token in enumerate(proximo.tolist()):

            if encerradas[i]:
                continue

            if token == EOS:
                encerradas[i] = True
            else:
                respostas_geradas[i].append(
                    aeris.vocabulario[token]
                )

        if encerradas.all():
            break

        tokens = torch.cat(
            [tokens, proximo.unsqueeze(1)],
            dim=1
        )

    return [
        {
            "resposta": "".join(r).strip(),
            "eos": encerradas[i].item()
        }
        for i, r in enumerate(respostas_geradas)
    ]

# =====================================
# 5. AVALIACAO DE FIDELIDADE
# =====================================

@torch.no_grad()
def avaliar():

    modelo.eval()

    _, loss = modelo(X, Y)

    geradas = gerar_lote(conceitos)

    resultados = []

    for conceito, gerada in zip(
        conceitos, geradas
    ):

        resultados.append({
            "conceito": conceito,
            "esperada": respostas[conceito],
            **gerada,
            "exata": (
                gerada["resposta"]
                == respostas[conceito].strip()
            )
        })

    acertos = sum(
        r["exata"] and r["eos"]
        for r in resultados
    )

    return loss.item(), acertos, resultados

# =====================================
# 6. VERSIONAMENTO EXPERIMENTAL
# =====================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"decoder_conceito_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Decoder_Condicionado"
)

melhor = (-1, float("-inf"))
melhor_passo = 0
historico = []

with mlflow.start_run(
    run_name=f"decoder_conceito_{identificador}"
) as run:

    mlflow.log_params({
        "learning_rate": LR,
        "passos_maximos": PASSOS,
        "conceitos": len(conceitos),
        "condicionamento": "somente_conceito",
        "sha256_decoder_origem": sha_decoder,
        "sha256_classificador": sha_lexical,
        "sha256_treino": aeris.checkpoint[
            "hashes_corpus"
        ]["treino"]["sha256"],
        "semente": 42
    })

    for passo in range(PASSOS + 1):

        if passo > 0:

            modelo.train()

            otimizador.zero_grad()

            _, loss = modelo(X, Y)

            if not torch.isfinite(loss):
                raise RuntimeError("Loss nao finita")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                modelo.parameters(),
                1.0,
                error_if_nonfinite=True
            )

            otimizador.step()

        if passo % 10 == 0:

            perda, acertos, resultados = avaliar()

            metricas = {
                "loss_fidelidade": perda,
                "respostas_canonicas_exatas": acertos,
                "taxa_fidelidade": acertos / 24
            }

            historico.append({
                "passo": passo,
                **metricas
            })

            mlflow.log_metrics(
                metricas, step=passo
            )

            print(
                f"Passo {passo}/{PASSOS}"
                f" | Loss: {perda:.6f}"
                f" | Fidelidade: {acertos}/24",
                flush=True
            )

            criterio = (acertos, -perda)

            if criterio > melhor:

                melhor = criterio
                melhor_passo = passo

                torch.save({
                    "modelo": modelo.state_dict(),
                    "configuracao": aeris.config,
                    "vocabulario": aeris.vocabulario,
                    "conceitos": conceitos,
                    "largura_prompt": aeris.largura,
                    "hashes_corpus": aeris.checkpoint[
                        "hashes_corpus"
                    ],
                    "tipo": "decoder_somente_conceito",
                    "passo": passo,
                    "sha256_origem": sha_decoder,
                    "metricas": metricas
                }, saida / "melhor.pt")

            if acertos == 24:

                print("Meta de fidelidade atingida.")
                break

    # =================================
    # 7. AVALIACAO DA COMBINACAO
    # =================================

    checkpoint = torch.load(
        saida / "melhor.pt",
        map_location="cpu",
        weights_only=True
    )

    modelo.load_state_dict(checkpoint["modelo"])

    perda, fidelidade, resultados = avaliar()

    previsoes = [
        combinada.identificar(r["pergunta"])
        for r in validacao
    ]

    geradas = gerar_lote([
        p["conceito"] for p in previsoes
    ])

    exatas = 0
    conceitos_corretos = 0
    avaliacao = []

    for item, previsao, gerada in zip(
        validacao, previsoes, geradas
    ):

        conceito_correto = (
            previsao["conceito"]
            == item["conceito"]
        )

        exata = (
            gerada["resposta"]
            == item["resposta"].strip()
        )

        conceitos_corretos += conceito_correto
        exatas += exata

        avaliacao.append({
            "pergunta": item["pergunta"],
            "esperada": item["resposta"],
            **previsao,
            **gerada,
            "exata": exata
        })

    # Confirma que os modelos anteriores
    # permanecem intactos.

    assert sha256(CHECKPOINT) == sha_decoder
    assert sha256(CHECKPOINT_LEXICAL) == sha_lexical

    resumo = {
        "melhor_passo": melhor_passo,
        "fidelidade_canonica": fidelidade,
        "conceitos_corretos_validacao": conceitos_corretos,
        "respostas_exatas_validacao": exatas,
        "total_validacao": len(validacao),
        "duracao_segundos": time.perf_counter() - inicio
    }

    for nome, conteudo in [
        ("resultado.json", resumo),
        ("historico.json", historico),
        ("fidelidade.json", resultados),
        ("validacao.json", avaliacao)
    ]:

        (saida / nome).write_text(
            json.dumps(
                conteudo,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    mlflow.log_metrics(resumo)
    mlflow.log_artifacts(str(saida))

    print("\nMLflow Run ID:", run.info.run_id)

print("\n--- RESULTADO FINAL ---")

for chave, valor in resumo.items():
    print(chave, ":", valor)

print("Checkpoints anteriores preservados: OK")
print("Novo checkpoint:", saida / "melhor.pt")
