from pathlib import Path
from collections import Counter
from datetime import datetime

import hashlib
import json
import math
import random
import re
import time
import unicodedata
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import mlflow

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

torch.manual_seed(42)
torch.set_num_threads(4)

inicio = time.perf_counter()

PASTA = (
    RAIZ / "data/linguagem/gold"
    / "versao_03_conceitual"
)

manifesto = json.loads(
    (PASTA / "manifesto.json").read_text(
        encoding="utf-8-sig"
    )
)

def carregar(nome):

    bruto = (PASTA / f"{nome}.jsonl").read_bytes()

    assert hashlib.sha256(bruto).hexdigest() == (
        manifesto["conjuntos"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = carregar("treino")
validacao = carregar("validacao")

conceitos = sorted({
    r["conceito"] for r in treino
})

classes = {
    c: i for i, c in enumerate(conceitos)
}

assert len(treino) == 288
assert len(validacao) == 24
assert len(conceitos) == 24

# =====================================
# 1. CARACTERISTICAS LEXICAIS
# =====================================

def extrair(texto):

    texto = unicodedata.normalize(
        "NFKD", texto.casefold()
    )

    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    )

    palavras = re.findall(
        r"\w+(?:[,.]\d+)?",
        texto
    )

    recursos = Counter()

    for palavra in palavras:

        recursos["w:" + palavra] += 1

        marcada = "^" + palavra + "$"

        for n in (3, 4, 5):

            for i in range(len(marcada) - n + 1):

                recursos[
                    "c:" + marcada[i:i+n]
                ] += 1

    for a, b in zip(palavras, palavras[1:]):

        recursos["b:" + a + "_" + b] += 1

    return recursos

# =====================================
# 2. VOCABULARIO E TF-IDF
# =====================================

def ajustar_vetorizador(registros):

    df = Counter()

    for item in registros:

        df.update(
            extrair(item["pergunta"]).keys()
        )

    vocabulario = sorted(
        t for t, freq in df.items()
        if freq >= 2
    )

    stoi = {
        t: i for i, t in enumerate(vocabulario)
    }

    idf = torch.tensor([
        math.log(
            (1 + len(registros)) / (1 + df[t])
        ) + 1
        for t in vocabulario
    ], dtype=torch.float32)

    return stoi, idf

def representar(registros, stoi, idf):

    X = torch.zeros(
        len(registros),
        len(stoi)
    )

    for i, item in enumerate(registros):

        for termo, freq in extrair(
            item["pergunta"]
        ).items():

            if termo in stoi:

                j = stoi[termo]

                X[i, j] = (
                    1 + math.log(freq)
                ) * idf[j]

    X = F.normalize(X, p=2, dim=1)

    Y = torch.tensor([
        classes[r["conceito"]]
        for r in registros
    ], dtype=torch.long)

    return X, Y

# =====================================
# 3. CLASSIFICACAO NEURAL
# =====================================

def treinar(registros):

    torch.manual_seed(42)

    stoi, idf = ajustar_vetorizador(
        registros
    )

    X, Y = representar(
        registros, stoi, idf
    )

    modelo = nn.Sequential(
        nn.Dropout(0.15),
        nn.Linear(
            len(stoi), len(conceitos)
        )
    )

    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=0.03,
        weight_decay=0.05
    )

    for epoca in range(180):

        modelo.train()

        otimizador.zero_grad()

        logits = modelo(X)

        loss = F.cross_entropy(
            logits, Y,
            label_smoothing=0.05
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Loss nao finita")

        loss.backward()
        otimizador.step()

    modelo.eval()

    return modelo, stoi, idf

@torch.no_grad()
def avaliar(modelo, stoi, idf, registros):

    X, Y = representar(
        registros, stoi, idf
    )

    logits = modelo(X)

    previsoes = logits.argmax(dim=-1)

    probs = torch.softmax(logits, dim=-1)

    acertos = (
        previsoes == Y
    ).sum().item()

    return acertos, previsoes, probs

# =====================================
# 4. VALIDACAO CRUZADA
# =====================================

grupos = {
    c: [] for c in conceitos
}

for item in treino:

    grupos[item["conceito"]].append(item)

rng = random.Random(42)

folds = [[], [], []]

for grupo in grupos.values():

    rng.shuffle(grupo)

    for i, item in enumerate(grupo):

        folds[i % 3].append(item)

print("\n--- VALIDACAO CRUZADA ---")

resultados_cv = []

for i in range(3):

    dados_treino = [
        item
        for j, fold in enumerate(folds)
        if j != i
        for item in fold
    ]

    dados_val = folds[i]

    modelo, stoi, idf = treinar(
        dados_treino
    )

    acertos, _, _ = avaliar(
        modelo, stoi, idf, dados_val
    )

    taxa = acertos / len(dados_val)

    resultados_cv.append(taxa)

    print(
        f"Fold {i+1}: "
        f"{acertos}/{len(dados_val)}"
        f" | Acc: {taxa:.2%}",
        flush=True
    )

media_cv = sum(resultados_cv) / 3

# =====================================
# 5. TREINAMENTO COMPLETO
# =====================================

modelo, stoi, idf = treinar(treino)

acertos_treino, _, _ = avaliar(
    modelo, stoi, idf, treino
)

acertos_val, previstos, probs = avaliar(
    modelo, stoi, idf, validacao
)

resultados = []

print("\n--- ERROS DE VALIDACAO ---")

for i, item in enumerate(validacao):

    previsto = conceitos[
        previstos[i].item()
    ]

    correto = previsto == item["conceito"]

    registro = {
        "pergunta": item["pergunta"],
        "esperado": item["conceito"],
        "previsto": previsto,
        "correto": correto,
        "probabilidade": probs[i].max().item()
    }

    resultados.append(registro)

    if not correto:

        print("\nPergunta:", item["pergunta"])
        print("Esperado:", item["conceito"])
        print("Previsto:", previsto)

# =====================================
# 6. VERSIONAMENTO EXPERIMENTAL
# =====================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"lexical_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

parametros = sum(
    p.numel() for p in modelo.parameters()
)

resumo = {
    "caracteristicas": len(stoi),
    "parametros": parametros,
    "acuracia_validacao_cruzada": media_cv,
    "acertos_treino": acertos_treino,
    "acertos_validacao": acertos_val,
    "total_validacao": len(validacao),
    "acuracia_validacao":
        acertos_val / len(validacao),
    "duracao_segundos":
        time.perf_counter() - inicio
}

torch.save({
    "modelo": modelo.state_dict(),
    "vocabulario": stoi,
    "idf": idf,
    "conceitos": conceitos,
    "tipo": "classificador_lexical",
    "hashes_corpus": manifesto["conjuntos"]
}, saida / "modelo.pt")

(saida / "resultado.json").write_text(
    json.dumps(resumo, indent=2),
    encoding="utf-8"
)

(saida / "validacao.json").write_text(
    json.dumps(
        resultados,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Referencia_Lexical"
)

with mlflow.start_run(
    run_name=f"lexical_{identificador}"
):

    mlflow.log_params({
        "epocas": 180,
        "learning_rate": 0.03,
        "dropout": 0.15,
        "weight_decay": 0.05,
        "label_smoothing": 0.05,
        "folds": 3,
        "ngram_caracteres": "3,4,5",
        "ngram_palavras": "1,2",
        "sha256_treino": manifesto[
            "conjuntos"
        ]["treino"]["sha256"]
    })

    mlflow.log_metrics(resumo)
    mlflow.log_artifacts(str(saida))

print("\n--- RESULTADO FINAL ---")

for chave, valor in resumo.items():

    print(chave, ":", valor)

print("Checkpoint:", saida / "modelo.pt")
