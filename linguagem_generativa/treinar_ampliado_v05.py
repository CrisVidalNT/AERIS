from pathlib import Path
from collections import Counter
from datetime import datetime

import hashlib
import json
import math
import os
import re
import time
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import pad_sequence

if __package__:
    from .modelo import ModeloLinguagem
else:
    from modelo import ModeloLinguagem

RAIZ = Path(__file__).resolve().parents[1]

PASTA = (
    RAIZ / "data/linguagem/gold"
    / "versao_05_lote02"
)

SEMENTE = 42
EPOCAS_LEXICAL = 180
PASSOS_DECODER = 1200

PAD = "<PAD>"
UNK = "<UNK>"
EOS = "<EOS>"

# =====================================
# 1. INTEGRIDADE DOS DADOS
# =====================================

def sha256(bruto):
    return hashlib.sha256(bruto).hexdigest()


def carregar(nome):

    manifesto = json.loads(
        (PASTA / "manifesto.json").read_text(
            encoding="utf-8-sig"
        )
    )

    bruto = (
        PASTA / f"{nome}.jsonl"
    ).read_bytes()

    assert sha256(bruto) == (
        manifesto["conjuntos"][nome]["sha256"]
    )

    registros = [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

    return registros


# =====================================
# 2. REPRESENTACAO LEXICAL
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
        r"\w+(?:[,.]\d+)?", texto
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


def ajustar_vetorizador(registros):

    df = Counter()

    for item in registros:

        df.update(
            extrair(item["pergunta"]).keys()
        )

    termos = sorted(
        t for t, freq in df.items()
        if freq >= 2
    )

    stoi = {
        t: i for i, t in enumerate(termos)
    }

    idf = torch.tensor([
        math.log(
            (1 + len(registros)) / (1 + df[t])
        ) + 1
        for t in termos
    ], dtype=torch.float32)

    return stoi, idf


def vetorizar(perguntas, stoi, idf):

    X = torch.zeros(
        len(perguntas), len(stoi)
    )

    for i, pergunta in enumerate(perguntas):

        for termo, freq in extrair(pergunta).items():

            if termo in stoi:

                j = stoi[termo]

                X[i, j] = (
                    1 + math.log(freq)
                ) * idf[j]

    return F.normalize(X, p=2, dim=1)


def criar_classificador(dimensao, classes):

    return nn.Sequential(
        nn.Dropout(0.15),
        nn.Linear(dimensao, classes)
    )


# =====================================
# 3. TOKENIZACAO DO DECODER
# =====================================

def segmentar(texto):

    return re.findall(
        r"\w+|[^\w\s]|\s+",
        texto,
        flags=re.UNICODE
    )


def criar_vocabulario(respostas, conceitos):

    textos = list(respostas.values())

    frequencias = Counter()

    for texto in textos:

        frequencias.update(segmentar(texto))

    caracteres = sorted(
        set("".join(textos))
    )

    palavras = sorted(
        p for p, freq in frequencias.items()
        if len(p) > 1
        and p.isalnum()
        and freq >= 2
    )

    vocabulario = (
        [PAD, UNK, EOS]
        + conceitos
        + caracteres
        + palavras
    )

    assert len(vocabulario) == len(set(vocabulario))

    return vocabulario


def codificar(texto, stoi):

    ids = []

    for parte in segmentar(texto):

        if parte in stoi:

            ids.append(stoi[parte])

        else:

            ids.extend(
                stoi.get(c, stoi[UNK])
                for c in parte
            )

    return ids


# =====================================
# 4. GERACAO AUTORREGRESSIVA
# =====================================

@torch.inference_mode()
def gerar_conceitos(
    modelo, vocabulario, conceitos,
    lista_conceitos, contexto
):

    modelo.eval()

    stoi = {
        t: i for i, t in enumerate(vocabulario)
    }

    tokens = torch.tensor(
        [[stoi[c]] for c in lista_conceitos],
        dtype=torch.long
    )

    respostas = [
        [] for _ in lista_conceitos
    ]

    encerradas = torch.zeros(
        len(lista_conceitos),
        dtype=torch.bool
    )

    proibidos = [
        stoi[PAD], stoi[UNK]
    ] + [stoi[c] for c in conceitos]

    eos = stoi[EOS]

    for _ in range(contexto):

        logits, _ = modelo(tokens)

        ultimo = logits[:, -1, :].clone()

        ultimo[:, proibidos] = float("-inf")

        proximo = ultimo.argmax(dim=-1)

        proximo[encerradas] = eos

        for i, token in enumerate(proximo.tolist()):

            if encerradas[i]:
                continue

            if token == eos:
                encerradas[i] = True
            else:
                respostas[i].append(
                    vocabulario[token]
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
        for i, r in enumerate(respostas)
    ]


# =====================================
# 5. TREINAMENTO
# =====================================

def executar():
    import mlflow


    os.chdir(RAIZ)

    torch.manual_seed(SEMENTE)
    torch.set_num_threads(4)

    inicio = time.perf_counter()

    treino = carregar("treino")
    validacao = carregar("validacao")

    assert len(treino) == 480
    assert len(validacao) == 48

    conceitos = sorted({
        r["conceito"] for r in treino
    })

    assert len(conceitos) == 48

    classes = {
        c: i for i, c in enumerate(conceitos)
    }

    respostas = {}

    for item in treino:

        c = item["conceito"]

        if c in respostas:
            assert respostas[c] == item["resposta"]

        respostas[c] = item["resposta"]

    assert len(respostas) == 48

    # =================================
    # CLASSIFICADOR LEXICAL
    # =================================

    stoi_lexical, idf = ajustar_vetorizador(
        treino
    )

    X = vetorizar(
        [r["pergunta"] for r in treino],
        stoi_lexical, idf
    )

    Y = torch.tensor([
        classes[r["conceito"]]
        for r in treino
    ])

    contagens = torch.bincount(
        Y, minlength=len(conceitos)
    ).float()

    # Compensa a diferenca de exemplos
    # entre os conceitos antigos e novos.

    pesos = 1.0 / contagens

    pesos = pesos / pesos.mean()

    classificador = criar_classificador(
        len(stoi_lexical), len(conceitos)
    )

    opt_lexical = torch.optim.AdamW(
        classificador.parameters(),
        lr=0.03,
        weight_decay=0.05
    )

    # =================================
    # DECODER CONDICIONADO
    # =================================

    vocabulario = criar_vocabulario(
        respostas, conceitos
    )

    stoi = {
        t: i for i, t in enumerate(vocabulario)
    }

    entradas = []
    alvos = []

    for conceito in conceitos:

        ids_resposta = codificar(
            respostas[conceito], stoi
        )

        assert stoi[UNK] not in ids_resposta

        assert "".join(
            vocabulario[i] for i in ids_resposta
        ) == respostas[conceito]

        ids = (
            [stoi[conceito]]
            + ids_resposta
            + [stoi[EOS]]
        )

        tokens = torch.tensor(
            ids, dtype=torch.long
        )

        entradas.append(tokens[:-1])
        alvos.append(tokens[1:])

    X_dec = pad_sequence(
        entradas,
        batch_first=True,
        padding_value=stoi[PAD]
    )

    Y_dec = pad_sequence(
        alvos,
        batch_first=True,
        padding_value=-100
    )

    contexto = max(
        128,
        math.ceil(X_dec.size(1) / 32) * 32
    )

    config = {
        "vocab_size": len(vocabulario),
        "d_model": 64,
        "num_heads": 4,
        "num_camadas": 2,
        "contexto": contexto,
        "dropout": 0.1
    }

    torch.manual_seed(SEMENTE)

    decoder = ModeloLinguagem(**config)

    opt_decoder = torch.optim.AdamW(
        decoder.parameters(),
        lr=0.001,
        weight_decay=0.01
    )

    parametros_lexical = sum(
        p.numel() for p in classificador.parameters()
    )

    parametros_decoder = sum(
        p.numel() for p in decoder.parameters()
    )

    print("\n--- AERIS V05 ---")
    print("Conceitos:", len(conceitos))
    print("Treino:", len(treino))
    print("Validacao:", len(validacao))
    print("Caracteristicas lexicais:", len(stoi_lexical))
    print("Vocabulario decoder:", len(vocabulario))
    print("Contexto decoder:", contexto)
    print("Parametros lexical:", parametros_lexical)
    print("Parametros decoder:", parametros_decoder)

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    saida = (
        RAIZ / "models/linguagem/ajustes"
        / f"ampliado_v05_{identificador}"
    )

    saida.mkdir(parents=True, exist_ok=False)

    manifesto = json.loads(
        (PASTA / "manifesto.json").read_text(
            encoding="utf-8-sig"
        )
    )

    hashes = manifesto["conjuntos"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(
        "AERIS_Conhecimento_Ampliado_V05"
    )

    historico = []

    with mlflow.start_run(
        run_name=f"ampliado_v05_{identificador}"
    ) as run:

        mlflow.log_params({
            **config,
            "conceitos": len(conceitos),
            "caracteristicas_lexicais": len(stoi_lexical),
            "parametros_lexical": parametros_lexical,
            "parametros_decoder": parametros_decoder,
            "epocas_lexical": EPOCAS_LEXICAL,
            "passos_maximos_decoder": PASSOS_DECODER,
            "lr_lexical": 0.03,
            "lr_decoder": 0.001,
            "class_weight": "inverse_frequency",
            "condicionamento": "token_conceitual",
            "inicializacao": "aleatoria",
            "corpus": "versao_05_lote02",
            "sha256_treino": hashes["treino"]["sha256"],
            "sha256_validacao": hashes["validacao"]["sha256"],
            "semente": SEMENTE
        })

        print("\n--- TREINAMENTO LEXICAL ---")

        for epoca in range(1, EPOCAS_LEXICAL + 1):

            classificador.train()

            opt_lexical.zero_grad()

            logits = classificador(X)

            loss = F.cross_entropy(
                logits,
                Y,
                weight=pesos,
                label_smoothing=0.05
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Loss lexical nao finita")

            loss.backward()
            opt_lexical.step()

            if epoca % 20 == 0:

                classificador.eval()

                with torch.no_grad():

                    acertos = (
                        classificador(X).argmax(dim=-1)
                        == Y
                    ).sum().item()

                print(
                    f"Epoca {epoca}/{EPOCAS_LEXICAL}"
                    f" | Loss: {loss.item():.4f}"
                    f" | Treino: {acertos}/{len(treino)}",
                    flush=True
                )

                mlflow.log_metrics({
                    "loss_lexical": loss.item(),
                    "acc_lexical_treino": acertos / len(treino)
                }, step=epoca)

        classificador.eval()

        arquivo_lexical = saida / "classificador.pt"

        torch.save({
            "modelo": classificador.state_dict(),
            "vocabulario": stoi_lexical,
            "idf": idf,
            "conceitos": conceitos,
            "hashes_corpus": hashes,
            "tipo": "classificador_lexical_v05"
        }, arquivo_lexical)

        # =============================
        # TREINAMENTO DO DECODER
        # =============================

        print("\n--- TREINAMENTO DO DECODER ---")

        melhor = (-1, float("-inf"))
        melhor_passo = 0

        arquivo_decoder = saida / "decoder.pt"

        for passo in range(PASSOS_DECODER + 1):

            if passo > 0:

                decoder.train()

                opt_decoder.zero_grad()

                _, loss = decoder(X_dec, Y_dec)

                if not torch.isfinite(loss):
                    raise RuntimeError("Loss decoder nao finita")

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    decoder.parameters(),
                    1.0,
                    error_if_nonfinite=True
                )

                opt_decoder.step()

            if passo % 50 == 0:

                decoder.eval()

                with torch.no_grad():

                    _, perda = decoder(
                        X_dec, Y_dec
                    )

                geradas = gerar_conceitos(
                    decoder, vocabulario,
                    conceitos, conceitos, contexto
                )

                fidelidade = sum(
                    r["resposta"] == respostas[c].strip()
                    and r["eos"]
                    for c, r in zip(conceitos, geradas)
                )

                metricas = {
                    "loss_decoder": perda.item(),
                    "fidelidade_canonica": fidelidade,
                    "taxa_fidelidade": fidelidade / len(conceitos)
                }

                historico.append({
                    "passo": passo,
                    **metricas
                })

                mlflow.log_metrics(
                    metricas, step=passo
                )

                print(
                    f"Passo {passo}/{PASSOS_DECODER}"
                    f" | Loss: {perda.item():.6f}"
                    f" | Fidelidade: {fidelidade}/48",
                    flush=True
                )

                criterio = (
                    fidelidade, -perda.item()
                )

                if criterio > melhor:

                    melhor = criterio
                    melhor_passo = passo

                    torch.save({
                        "modelo": decoder.state_dict(),
                        "configuracao": config,
                        "vocabulario": vocabulario,
                        "conceitos": conceitos,
                        "hashes_corpus": hashes,
                        "tipo": "decoder_conceitual_v05",
                        "passo": passo,
                        "fidelidade": fidelidade
                    }, arquivo_decoder)

                if fidelidade == len(conceitos):

                    print("Meta de fidelidade atingida.")
                    break

        # =============================
        # INFERENCIA COMBINADA
        # =============================

        checkpoint = torch.load(
            arquivo_decoder,
            map_location="cpu",
            weights_only=True
        )

        decoder.load_state_dict(
            checkpoint["modelo"]
        )

        decoder.eval()

        X_val = vetorizar(
            [r["pergunta"] for r in validacao],
            stoi_lexical, idf
        )

        with torch.no_grad():

            logits = classificador(X_val)

            probabilidades = torch.softmax(
                logits, dim=-1
            )

            valores, indices = probabilidades.topk(
                2, dim=-1
            )

        previstos = [
            conceitos[i]
            for i in indices[:, 0].tolist()
        ]

        geradas = gerar_conceitos(
            decoder, vocabulario,
            conceitos, previstos, contexto
        )

        resultados = []

        print("\n--- VALIDACAO COMBINADA ---")

        for i, (item, previsto, gerada) in enumerate(
            zip(validacao, previstos, geradas)
        ):

            entrada_valida = bool(
                X_val[i].abs().sum().item() > 0
            )

            conceito_correto = (
                entrada_valida
                and previsto == item["conceito"]
            )

            exata = (
                entrada_valida
                and gerada["eos"]
                and gerada["resposta"] == item["resposta"].strip()
            )

            resultados.append({
                "pergunta": item["pergunta"],
                "esperada": item["resposta"],
                "conceito_esperado": item["conceito"],
                "conceito_previsto": previsto,
                "conceito_correto": conceito_correto,
                "entrada_valida": entrada_valida,
                "pontuacao": valores[i, 0].item(),
                "margem": (
                    valores[i, 0] - valores[i, 1]
                ).item(),
                **gerada,
                "exata": exata
            })

            print("\nPergunta:", item["pergunta"])
            print("AERIS:", gerada["resposta"])
            print("Esperada:", item["resposta"])
            print("Exata:", exata)

        antigos = [
            r for r in resultados
            if int(
                r["conceito_esperado"]
                .replace("<CONCEITO_", "")
                .replace(">", "")
            ) <= 24
        ]

        novos = [
            r for r in resultados
            if r not in antigos
        ]

        assert len(antigos) == 24
        assert len(novos) == 24

        exatas = sum(
            r["exata"] for r in resultados
        )

        acertos = sum(
            r["conceito_correto"]
            for r in resultados
        )

        resumo = {
            "conceitos": len(conceitos),
            "perguntas_treino": len(treino),
            "perguntas_validacao": len(validacao),
            "conceitos_corretos": acertos,
            "respostas_exatas": exatas,
            "taxa_respostas_exatas": exatas / len(validacao),
            "acertos_conceitos_antigos": sum(
                r["exata"] for r in antigos
            ),
            "acertos_conceitos_novos": sum(
                r["exata"] for r in novos
            ),
            "fidelidade_canonica": melhor[0],
            "melhor_passo_decoder": melhor_passo,
            "parametros_lexical": parametros_lexical,
            "parametros_decoder": parametros_decoder,
            "parametros_totais": (
                parametros_lexical + parametros_decoder
            ),
            "duracao_segundos": time.perf_counter() - inicio
        }

        for nome, dados in [
            ("historico.json", historico),
            ("validacao.json", resultados),
            ("resultado.json", resumo)
        ]:

            (saida / nome).write_text(
                json.dumps(
                    dados,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

        mlflow.log_metrics(resumo)

        mlflow.log_params({
            "sha256_decoder": sha256(
                arquivo_decoder.read_bytes()
            ),
            "sha256_classificador": sha256(
                arquivo_lexical.read_bytes()
            )
        })

        mlflow.log_artifacts(str(saida))

        print("\nMLflow Run ID:", run.info.run_id)

    print("\n--- RESULTADO FINAL ---")

    for chave, valor in resumo.items():

        print(chave, ":", valor)

    print("Classificador:", arquivo_lexical)
    print("Decoder:", arquivo_decoder)
    print("Diretorio:", saida)


if __name__ == "__main__":
    executar()
