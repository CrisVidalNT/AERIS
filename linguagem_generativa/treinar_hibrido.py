from pathlib import Path
from datetime import datetime
from collections import Counter

import hashlib
import json
import re
import os
import sys
import time

import mlflow
import torch

from torch.nn.utils.rnn import pad_sequence
from modelo import ModeloLinguagem
from tokenizador import carregar_gold, obter_batch

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

GOLD = RAIZ / "data/linguagem/gold"

PASSOS = 2400
BATCH = 16
LR = 0.0007
LARGURA_PROMPT = 48
CONTEXTO = 128
SEMENTE = 42

torch.manual_seed(SEMENTE)
torch.set_num_threads(4)

rng = torch.Generator()
rng.manual_seed(SEMENTE)

inicio = time.perf_counter()

# ======================================
# 1. CORPUS VERSIONADO
# ======================================

textos, manifesto_base = carregar_gold(
    GOLD / "versao_01"
)

pasta = GOLD / "versao_02_instrucional"

manifesto = json.loads(
    (pasta / "manifesto.json").read_text(
        encoding="utf-8-sig"
    )
)

def ler_registros(nome):

    bruto = (
        pasta / f"{nome}.jsonl"
    ).read_bytes()

    assert hashlib.sha256(bruto).hexdigest() == (
        manifesto["conjuntos"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = ler_registros("treino")
validacao = ler_registros("validacao")

assert len(treino) == 96
assert len(validacao) == 24

assert not (
    {r["pergunta"].casefold() for r in treino}
    &
    {r["pergunta"].casefold() for r in validacao}
)

# ======================================
# 2. TOKENIZADOR HIBRIDO PROPRIO
# ======================================

PAD = "<PAD>"
UNK = "<UNK>"
SEP = "<SEP>"
EOS = "<EOS>"

def segmentar(texto):

    return re.findall(
        r"\w+|[^\w\s]|\s+",
        texto,
        flags=re.UNICODE
    )

# O vocabulario utiliza somente dados de treino.

fontes = [textos["treino"]]

for item in treino:

    fontes.append(item["pergunta"].lower())
    fontes.append(item["resposta"])

frequencias = Counter()

for texto in fontes:
    frequencias.update(segmentar(texto))

caracteres = sorted(
    set("".join(fontes))
)

palavras = sorted(
    p for p, frequencia in frequencias.items()
    if len(p) > 1
    and p.isalnum()
    and frequencia >= 2
)

vocabulario = (
    [PAD, UNK, SEP, EOS]
    + caracteres
    + palavras
)

assert len(vocabulario) == len(set(vocabulario))

stoi = {
    token: i
    for i, token in enumerate(vocabulario)
}

def codificar(texto):

    ids = []

    for parte in segmentar(texto):

        if parte in stoi:

            ids.append(stoi[parte])

        else:

            # Palavra rara: decomposicao em caracteres.
            ids.extend(
                stoi.get(c, stoi[UNK])
                for c in parte
            )

    return ids

def decodificar(ids):

    return "".join(
        vocabulario[i]
        for i in ids
        if i not in {
            stoi[PAD], stoi[SEP], stoi[EOS]
        }
    )

for texto in fontes:

    assert decodificar(
        codificar(texto)
    ) == texto

print("\n--- TOKENIZADOR HIBRIDO ---")
print("Caracteres:", len(caracteres))
print("Palavras aprendidas:", len(palavras))
print("Vocabulario total:", len(vocabulario))

exemplo = "poluição atmosférica"

print("Texto:", exemplo)
print("Tokens:", [
    vocabulario[i]
    for i in codificar(exemplo)
])

# ======================================
# 3. PREPARACAO DOS EXEMPLOS
# ======================================

def montar_prompt(pergunta):

    ids = codificar(pergunta.lower().strip())

    ids.append(stoi[SEP])

    if len(ids) > LARGURA_PROMPT:

        raise ValueError(
            "Pergunta excede o contexto reservado"
        )

    return (
        [stoi[PAD]] * (LARGURA_PROMPT - len(ids))
        + ids
    )

def preparar(registros):

    exemplos = []
    desconhecidos = 0

    for item in registros:

        prefixo = montar_prompt(
            item["pergunta"]
        )

        resposta = codificar(item["resposta"])

        desconhecidos += (
            prefixo.count(stoi[UNK])
            + resposta.count(stoi[UNK])
        )

        ids = (
            prefixo
            + resposta
            + [stoi[EOS]]
        )

        assert len(ids) - 1 <= CONTEXTO

        tokens = torch.tensor(
            ids, dtype=torch.long
        )

        X = tokens[:-1]
        Y = tokens[1:].clone()

        # Ignorar os alvos da pergunta.
        Y[:len(prefixo) - 1] = -100

        exemplos.append((X, Y))

    print("Tokens desconhecidos:", desconhecidos)

    return exemplos

print("\nPreparando treino:")
dados_treino = preparar(treino)

print("\nPreparando validacao:")
dados_val = preparar(validacao)

dados_lm = torch.tensor(
    codificar(textos["treino"]),
    dtype=torch.long
)

dados_lm_val = torch.tensor(
    codificar(textos["validacao"]),
    dtype=torch.long
)

def montar_batch(exemplos, indices):

    X = pad_sequence(
        [exemplos[i][0] for i in indices],
        batch_first=True,
        padding_value=stoi[PAD]
    )

    Y = pad_sequence(
        [exemplos[i][1] for i in indices],
        batch_first=True,
        padding_value=-100
    )

    return X, Y

# ======================================
# 4. TRANSFORMER COM NOVO VOCABULARIO
# ======================================

config = {
    "vocab_size": len(vocabulario),
    "d_model": 64,
    "num_heads": 4,
    "num_camadas": 2,
    "contexto": CONTEXTO,
    "dropout": 0.1
}

modelo = ModeloLinguagem(**config)

parametros = sum(
    p.numel()
    for p in modelo.parameters()
)

print("\nParametros treinaveis:", parametros)
print("Tokens do corpus original:", len(dados_lm))

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LR,
    weight_decay=0.01
)

# ======================================
# 5. GERACAO AUTORREGRESSIVA
# ======================================

@torch.no_grad()
def gerar_lote(perguntas):

    modelo.eval()

    tokens = torch.tensor(
        [montar_prompt(p) for p in perguntas],
        dtype=torch.long
    )

    respostas = [[] for _ in perguntas]

    encerradas = torch.zeros(
        len(perguntas), dtype=torch.bool
    )

    for _ in range(CONTEXTO - LARGURA_PROMPT):

        logits, _ = modelo(tokens)

        ultimo = logits[:, -1, :].clone()

        # Tokens estruturais nao devem aparecer
        # no corpo da resposta.

        ultimo[:, [
            stoi[PAD],
            stoi[UNK],
            stoi[SEP]
        ]] = float("-inf")

        proximo = ultimo.argmax(dim=-1)

        proximo[encerradas] = stoi[EOS]

        for i, token in enumerate(proximo.tolist()):

            if encerradas[i]:
                continue

            if token == stoi[EOS]:

                encerradas[i] = True

            else:

                respostas[i].append(token)

        if encerradas.all():
            break

        tokens = torch.cat(
            [tokens, proximo.unsqueeze(1)],
            dim=1
        )

    return [
        decodificar(r).strip()
        for r in respostas
    ]

# ======================================
# 6. VALIDACAO
# ======================================

@torch.no_grad()
def avaliar(exemplos):

    modelo.eval()

    soma = 0.0
    total = 0
    acertos = 0

    for i in range(0, len(exemplos), BATCH):

        indices = list(range(
            i, min(i + BATCH, len(exemplos))
        ))

        X, Y = montar_batch(
            exemplos, indices
        )

        logits, loss = modelo(X, Y)

        mascara = Y != -100
        n = mascara.sum().item()

        soma += loss.item() * n

        acertos += (
            (logits.argmax(dim=-1) == Y)
            & mascara
        ).sum().item()

        total += n

    return soma / total, acertos / total

@torch.no_grad()
def avaliar_linguagem():

    modelo.eval()

    soma = 0.0
    total = 0

    for i in range(0, len(dados_lm_val) - 1, CONTEXTO):

        trecho = dados_lm_val[
            i:i + CONTEXTO + 1
        ]

        X = trecho[:-1].unsqueeze(0)
        Y = trecho[1:].unsqueeze(0)

        _, loss = modelo(X, Y)

        soma += loss.item() * Y.numel()
        total += Y.numel()

    return soma / total

# ======================================
# 7. MLFLOW E CHECKPOINTS
# ======================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"hibrido_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Tokenizacao_Hibrida"
)

melhor_criterio = (-1, float("-inf"))
melhor_passo = 0
melhores_respostas = []
historico = []

def validar(passo):

    global melhor_criterio
    global melhor_passo
    global melhores_respostas

    perda_treino, acc_treino = avaliar(
        dados_treino
    )

    perda_val, acc_val = avaliar(
        dados_val
    )

    perda_lm = avaliar_linguagem()

    resultados = []

    for i in range(0, len(validacao), BATCH):

        grupo = validacao[i:i+BATCH]

        respostas = gerar_lote([
            r["pergunta"] for r in grupo
        ])

        for item, resposta in zip(grupo, respostas):

            resultados.append({
                "pergunta": item["pergunta"],
                "esperada": item["resposta"],
                "gerada": resposta,
                "exata": (
                    resposta.strip()
                    == item["resposta"].strip()
                )
            })

    exatas = sum(
        r["exata"] for r in resultados
    )

    metricas = {
        "loss_inst_treino": perda_treino,
        "loss_inst_validacao": perda_val,
        "acc_inst_treino": acc_treino,
        "acc_inst_validacao": acc_val,
        "loss_validacao_linguagem": perda_lm,
        "respostas_exatas": exatas,
        "taxa_respostas_exatas": exatas / len(validacao)
    }

    historico.append({
        "passo": passo,
        **metricas
    })

    mlflow.log_metrics(metricas, step=passo)

    print(
        f"\nPasso {passo}/{PASSOS}"
        f"\nLoss treino: {perda_treino:.4f}"
        f"\nLoss validacao: {perda_val:.4f}"
        f"\nAcc validacao: {acc_val:.2%}"
        f"\nLoss linguagem: {perda_lm:.4f}"
        f"\nRespostas exatas: {exatas}/24",
        flush=True
    )

    criterio = (exatas, -perda_val)

    if criterio > melhor_criterio:

        melhor_criterio = criterio
        melhor_passo = passo
        melhores_respostas = resultados

        temporario = saida / "melhor.pt.tmp"

        torch.save({
            "modelo": modelo.state_dict(),
            "otimizador": otimizador.state_dict(),
            "configuracao": config,
            "vocabulario": vocabulario,
            "passo": passo,
            "largura_prompt": LARGURA_PROMPT,
            "tipo": "tokenizacao_hibrida",
            "tokenizador": "palavras_caracteres_v1",
            "loss_inst_validacao": perda_val,
            "respostas_exatas": exatas,
            "sha256_corpus_base": manifesto_base[
                "conjuntos"
            ]["treino"]["sha256"],
            "sha256_treino_instrucional": manifesto[
                "conjuntos"
            ]["treino"]["sha256"],
            "sha256_validacao_instrucional": manifesto[
                "conjuntos"
            ]["validacao"]["sha256"]
        }, temporario)

        temporario.replace(saida / "melhor.pt")

        (saida / "respostas_validacao.json").write_text(
            json.dumps(
                resultados,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        print("Melhor checkpoint salvo.")

    return exatas

# ======================================
# 8. TREINAMENTO
# ======================================

with mlflow.start_run(
    run_name=f"hibrido_{identificador}"
) as run:

    mlflow.log_params({
        **config,
        "tokenizador": "palavras_caracteres_v1",
        "frequencia_minima_palavra": 2,
        "parametros": parametros,
        "largura_prompt": LARGURA_PROMPT,
        "learning_rate": LR,
        "passos_maximos": PASSOS,
        "batch_size": BATCH,
        "peso_instrucional": 0.95,
        "peso_linguagem": 0.05,
        "semente": SEMENTE,
        "sha256_treino_instrucional": manifesto[
            "conjuntos"
        ]["treino"]["sha256"],
        "sha256_validacao_instrucional": manifesto[
            "conjuntos"
        ]["validacao"]["sha256"]
    })

    print("\n--- TREINAMENTO HIBRIDO ---")
    print("MLflow Run ID:", run.info.run_id)

    validar(0)

    for passo in range(1, PASSOS + 1):

        modelo.train()

        indices = torch.randint(
            0, len(dados_treino),
            (BATCH,),
            generator=rng
        ).tolist()

        X, Y = montar_batch(
            dados_treino, indices
        )

        X_lm, Y_lm = obter_batch(
            dados_lm,
            CONTEXTO,
            4,
            rng
        )

        otimizador.zero_grad()

        _, loss_inst = modelo(X, Y)

        _, loss_lm = modelo(X_lm, Y_lm)

        loss = (
            0.95 * loss_inst
            + 0.05 * loss_lm
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Loss nao finita")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            1.0,
            error_if_nonfinite=True
        )

        otimizador.step()

        if passo % 50 == 0:

            mlflow.log_metrics({
                "loss_batch": loss.item(),
                "loss_batch_inst": loss_inst.item(),
                "loss_batch_lm": loss_lm.item()
            }, step=passo)

            print(
                f"Treinando {passo}/{PASSOS}"
                f" | Loss: {loss.item():.4f}",
                flush=True
            )

        if passo % 200 == 0:

            exatas = validar(passo)

            if exatas == len(validacao):
                break

    resumo = {
        "mlflow_run_id": run.info.run_id,
        "melhor_passo": melhor_passo,
        "respostas_exatas": melhor_criterio[0],
        "perguntas_validacao": len(validacao),
        "passos_executados": passo,
        "parametros": parametros,
        "vocabulario": len(vocabulario),
        "duracao_segundos": time.perf_counter() - inicio
    }

    for nome, conteudo in [
        ("historico.json", historico),
        ("resultado.json", resumo),
        ("vocabulario.json", vocabulario)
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
        "melhor_passo": melhor_passo,
        "melhor_total_exatas": melhor_criterio[0],
        "duracao_segundos": resumo["duracao_segundos"]
    })

    mlflow.log_artifacts(str(saida))

print("\n--- MELHORES RESPOSTAS DE VALIDACAO ---")

for item in melhores_respostas:

    print("\nPergunta:", item["pergunta"])
    print("AERIS:", item["gerada"])
    print("Esperada:", item["esperada"])
    print("Exata:", item["exata"])

print("\n--- TREINAMENTO FINALIZADO ---")

for chave, valor in resumo.items():
    print(chave, ":", valor)

print("Checkpoint:", saida / "melhor.pt")
