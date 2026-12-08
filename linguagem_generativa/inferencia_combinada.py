from pathlib import Path
from collections import Counter
from datetime import datetime

import hashlib
import json
import math
import os
import re
import unicodedata
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .inferencia_conceitual import AerisGenerativa
else:
    from inferencia_conceitual import AerisGenerativa

RAIZ = Path(__file__).resolve().parents[1]

CHECKPOINT_LEXICAL = (
    RAIZ / "models/linguagem/ajustes"
    / "lexical_20261208_124134_939449"
    / "modelo.pt"
)


class AerisCombinada:

    def __init__(self):

        # Transformer generativo treinado

        self.aeris = AerisGenerativa()

        # Classificador lexical treinado

        self.checkpoint = torch.load(
            CHECKPOINT_LEXICAL,
            map_location="cpu",
            weights_only=True
        )

        self.stoi = self.checkpoint[
            "vocabulario"
        ]

        self.idf = self.checkpoint["idf"]

        self.conceitos = self.checkpoint[
            "conceitos"
        ]

        assert self.conceitos == (
            self.aeris.conceitos
        )

        assert self.checkpoint["hashes_corpus"] == (
            self.aeris.checkpoint["hashes_corpus"]
        )

        self.classificador = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(
                len(self.stoi),
                len(self.conceitos)
            )
        )

        self.classificador.load_state_dict(
            self.checkpoint["modelo"]
        )

        self.classificador.eval()
        self.aeris.modelo.eval()

    # =====================================
    # 1. REPRESENTACAO LEXICAL
    # =====================================

    def extrair(self, texto):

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

                for i in range(
                    len(marcada) - n + 1
                ):

                    recursos[
                        "c:" + marcada[i:i+n]
                    ] += 1

        for a, b in zip(
            palavras, palavras[1:]
        ):

            recursos[
                "b:" + a + "_" + b
            ] += 1

        return recursos

    def representar(self, pergunta):

        X = torch.zeros(
            1, len(self.stoi)
        )

        for termo, freq in self.extrair(
            pergunta
        ).items():

            if termo in self.stoi:

                j = self.stoi[termo]

                X[0, j] = (
                    1 + math.log(freq)
                ) * self.idf[j]

        if torch.count_nonzero(X).item() == 0:

            raise ValueError(
                "Nenhuma caracteristica lexical conhecida."
            )

        return F.normalize(
            X, p=2, dim=1
        )

    # =====================================
    # 2. IDENTIFICACAO DO CONCEITO
    # =====================================

    @torch.inference_mode()
    def identificar(self, pergunta):

        X = self.representar(pergunta)

        logits = self.classificador(X)

        probs = torch.softmax(
            logits, dim=-1
        )

        valores, indices = probs.topk(
            2, dim=-1
        )

        classe = indices[0, 0].item()

        return {
            "conceito": self.conceitos[classe],
            "probabilidade_conceito":
                valores[0, 0].item(),
            "margem_conceitual": (
                valores[0, 0] - valores[0, 1]
            ).item()
        }

    # =====================================
    # 3. GERACAO AUTORREGRESSIVA
    # =====================================

    @torch.inference_mode()
    def gerar(self, pergunta):

        inicio = time.perf_counter()

        ids = self.aeris.montar_prompt(
            pergunta
        )

        previsao = self.identificar(pergunta)

        conceito = previsao["conceito"]

        # Conceito previsto pelo classificador.
        # Nenhum gabarito e consultado.

        ids.append(
            self.aeris.stoi[conceito]
        )

        tokens = torch.tensor(
            [ids], dtype=torch.long
        )

        resposta = []

        proibidos = [
            self.aeris.stoi["<PAD>"],
            self.aeris.stoi["<UNK>"],
            self.aeris.stoi["<SEP>"]
        ] + self.aeris.ids_conceitos.tolist()

        eos = self.aeris.stoi["<EOS>"]

        encerrada = False

        while tokens.size(1) <= self.aeris.contexto:

            logits, _ = self.aeris.modelo(
                tokens
            )

            ultimo = logits[:, -1, :].clone()

            ultimo[:, proibidos] = float("-inf")

            proximo = ultimo.argmax(
                dim=-1,
                keepdim=True
            )

            token = proximo.item()

            if token == eos:

                encerrada = True
                break

            resposta.append(
                self.aeris.vocabulario[token]
            )

            tokens = torch.cat(
                [tokens, proximo],
                dim=1
            )

        return {
            **previsao,
            "resposta": "".join(resposta).strip(),
            "encerramento_eos": encerrada,
            "duracao_segundos":
                time.perf_counter() - inicio
        }


# =====================================
# 4. AVALIACAO DA ARQUITETURA COMBINADA
# =====================================

def avaliar():

    import mlflow

    os.chdir(RAIZ)

    torch.set_num_threads(4)

    aeris = AerisCombinada()

    pasta = (
        RAIZ / "data/linguagem/gold"
        / "versao_03_conceitual"
    )

    bruto = (
        pasta / "validacao.jsonl"
    ).read_bytes()

    assert hashlib.sha256(
        bruto
    ).hexdigest() == aeris.checkpoint[
        "hashes_corpus"
    ]["validacao"]["sha256"]

    registros = [
        json.loads(linha)
        for linha in bruto.decode(
            "utf-8"
        ).splitlines()
        if linha.strip()
    ]

    resultados = []

    print("\n--- AERIS COMBINADA ---")

    for item in registros:

        try:

            previsao = aeris.gerar(
                item["pergunta"]
            )

        except ValueError as erro:

            previsao = {
                "conceito": None,
                "resposta": "",
                "encerramento_eos": False,
                "erro": str(erro)
            }

        conceito_correto = (
            previsao["conceito"]
            == item["conceito"]
        )

        exata = (
            previsao["resposta"].strip()
            == item["resposta"].strip()
        )

        resultados.append({
            "pergunta": item["pergunta"],
            "resposta_esperada": item["resposta"],
            "conceito_esperado": item["conceito"],
            **previsao,
            "conceito_correto": conceito_correto,
            "resposta_exata": exata
        })

        print("\nPergunta:", item["pergunta"])
        print("AERIS:", previsao["resposta"])
        print("Esperada:", item["resposta"])
        print("Conceito correto:", conceito_correto)
        print("Resposta exata:", exata)

    total = len(resultados)

    conceitos_corretos = sum(
        r["conceito_correto"]
        for r in resultados
    )

    exatas = sum(
        r["resposta_exata"]
        for r in resultados
    )

    resumo = {
        "perguntas_validacao": total,
        "conceitos_corretos": conceitos_corretos,
        "respostas_exatas": exatas,
        "acuracia_conceitual":
            conceitos_corretos / total,
        "taxa_respostas_exatas":
            exatas / total,
        "respostas_encerradas_eos": sum(
            r["encerramento_eos"]
            for r in resultados
        ),
        "parametros_classificador": sum(
            p.numel()
            for p in aeris.classificador.parameters()
        ),
        "parametros_decoder": sum(
            p.numel()
            for p in aeris.aeris.modelo.parameters()
        )
    }

    resumo["parametros_totais"] = (
        resumo["parametros_classificador"]
        + resumo["parametros_decoder"]
    )

    destino = RAIZ / "docs/linguagem"

    destino.mkdir(
        parents=True, exist_ok=True
    )

    identificador = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    arquivo = destino / (
        f"avaliacao_combinada_{identificador}.json"
    )

    arquivo.write_text(
        json.dumps({
            "resumo": resumo,
            "resultados": resultados
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "AERIS_Arquitetura_Combinada"
    )

    with mlflow.start_run(
        run_name="validacao_combinada"
    ):

        mlflow.log_params({
            "arquitetura":
                "classificador_lexical_decoder",
            "sha256_classificador":
                hashlib.sha256(
                    CHECKPOINT_LEXICAL.read_bytes()
                ).hexdigest(),
            "run_decoder":
                "eb0d3878dcef42ffb0626df427719176",
            "corpus": "versao_03_conceitual",
            "sha256_validacao":
                hashlib.sha256(bruto).hexdigest(),
            "novo_treinamento": False
        })

        mlflow.log_metrics(resumo)
        mlflow.log_artifact(str(arquivo))

    print("\n--- RESULTADO FINAL ---")

    for chave, valor in resumo.items():
        print(chave, ":", valor)

    print("Relatorio:", arquivo)


if __name__ == "__main__":
    avaliar()
