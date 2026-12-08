from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import sys
import time

import torch

if __package__:
    from .treinar_ampliado_v05 import (
        ModeloLinguagem,
        criar_classificador,
        vetorizar,
        gerar_conceitos
    )
else:
    from treinar_ampliado_v05 import (
        ModeloLinguagem,
        criar_classificador,
        vetorizar,
        gerar_conceitos
    )

RAIZ = Path(__file__).resolve().parents[1]

MODELOS = (
    RAIZ / "models/linguagem/ajustes"
    / "ampliado_v05_20261208_130910_057834"
)

LEXICAL = MODELOS / "classificador.pt"
DECODER = MODELOS / "decoder.pt"
POLITICA = MODELOS / "politica.json"

GOLD = RAIZ / "data/linguagem/gold"

AVISO = (
    "Ainda não possuo conhecimento suficiente "
    "para responder a essa pergunta com confiança. "
    "Tente reformulá-la."
)

def sha256(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()


class AerisV05:

    def __init__(self, usar_politica=True):

        self.lex = torch.load(
            LEXICAL,
            map_location="cpu",
            weights_only=True
        )

        self.dec = torch.load(
            DECODER,
            map_location="cpu",
            weights_only=True
        )

        self.conceitos = self.lex["conceitos"]

        assert len(self.conceitos) == 48

        assert self.conceitos == (
            self.dec["conceitos"]
        )

        assert self.lex["hashes_corpus"] == (
            self.dec["hashes_corpus"]
        )

        self.classificador = criar_classificador(
            len(self.lex["vocabulario"]),
            len(self.conceitos)
        )

        self.classificador.load_state_dict(
            self.lex["modelo"]
        )

        self.classificador.eval()

        self.decoder = ModeloLinguagem(
            **self.dec["configuracao"]
        )

        self.decoder.load_state_dict(
            self.dec["modelo"]
        )

        self.decoder.eval()

        self.politica = None

        if usar_politica:

            self.politica = json.loads(
                POLITICA.read_text(
                    encoding="utf-8"
                )
            )

            assert self.politica["sha256_decoder"] == (
                sha256(DECODER)
            )

            assert self.politica["sha256_classificador"] == (
                sha256(LEXICAL)
            )

    @torch.inference_mode()
    def identificar(self, pergunta):

        if not isinstance(pergunta, str):
            raise ValueError("Entrada invalida")

        pergunta = pergunta.strip()

        if not pergunta or len(pergunta) > 500:
            raise ValueError("Entrada invalida")

        X = vetorizar(
            [pergunta],
            self.lex["vocabulario"],
            self.lex["idf"]
        )

        if not torch.count_nonzero(X).item():
            raise ValueError(
                "Nenhuma caracteristica conhecida"
            )

        logits = self.classificador(X)

        probs = torch.softmax(
            logits, dim=-1
        )

        valores, indices = probs.topk(
            2, dim=-1
        )

        return {
            "conceito": self.conceitos[
                indices[0, 0].item()
            ],
            "pontuacao": valores[0, 0].item(),
            "margem": (
                valores[0, 0] - valores[0, 1]
            ).item()
        }

    def gerar_conceito(self, conceito):

        return gerar_conceitos(
            self.decoder,
            self.dec["vocabulario"],
            self.conceitos,
            [conceito],
            self.dec["configuracao"]["contexto"]
        )[0]

    def abster(self, motivo):

        return {
            "resposta": AVISO,
            "abstencao": True,
            "metodo": "abstencao",
            "motivo": motivo
        }

    def gerar(self, pergunta):

        if self.politica is None:
            raise RuntimeError("Politica ausente")

        try:

            previsao = self.identificar(pergunta)

        except ValueError:

            return self.abster("entrada_invalida")

        if not aceitar(previsao, self.politica):

            return self.abster(
                "incerteza_conceitual"
            )

        gerada = self.gerar_conceito(
            previsao["conceito"]
        )

        if not (
            gerada["eos"]
            and gerada["resposta"].strip()
        ):

            return self.abster(
                "geracao_incompleta"
            )

        return {
            **previsao,
            **gerada,
            "abstencao": False,
            "metodo": "classificador_lexical_decoder_v05"
        }


# =====================================
# POLITICA DE ABSTENCAO
# =====================================

def aceitar(item, politica):

    return (
        not politica.get("bloquear_tudo", False)
        and item.get("entrada_valida", True)
        and item["pontuacao"] >= politica["limite_p"]
        and item["margem"] >= politica["limite_m"]
    )


def carregar(pasta, conjunto):

    manifesto = json.loads(
        (pasta / "manifesto.json").read_text(
            encoding="utf-8-sig"
        )
    )

    arquivo = pasta / f"{conjunto}.jsonl"

    assert sha256(arquivo) == (
        manifesto["conjuntos"][conjunto]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in arquivo.read_text(
            encoding="utf-8"
        ).splitlines()
        if linha.strip()
    ]


def avaliar_itens(aeris, registros, interno):

    resultados = []

    for item in registros:

        resultado = {
            "pergunta": item["pergunta"],
            "esperada": item.get("resposta"),
            "conceito_esperado": item.get("conceito"),
            "entrada_valida": True,
            "exata": False,
            "eos": False
        }

        try:

            previsao = aeris.identificar(
                item["pergunta"]
            )

            resultado.update(previsao)

            if interno:

                gerada = aeris.gerar_conceito(
                    previsao["conceito"]
                )

                resultado.update(gerada)

                resultado["exata"] = (
                    gerada["eos"]
                    and gerada["resposta"]
                    == item["resposta"].strip()
                )

        except ValueError as erro:

            resultado.update({
                "entrada_valida": False,
                "pontuacao": 0.0,
                "margem": 0.0,
                "erro": str(erro)
            })

        resultados.append(resultado)

    return resultados


def avaliar():
    import mlflow


    os.chdir(RAIZ)

    aeris = AerisV05(
        usar_politica=False
    )

    V05 = GOLD / "versao_05_lote02"
    V04 = GOLD / "versao_04_avaliacao"

    assert sha256(V05 / "validacao.jsonl") == (
        aeris.dec["hashes_corpus"]["validacao"]["sha256"]
    )

    validacao = avaliar_itens(
        aeris,
        carregar(V05, "validacao"),
        True
    )

    externas = avaliar_itens(
        aeris,
        carregar(V04, "calibracao_externa"),
        False
    )

    assert len(validacao) == 48
    assert len(externas) == 12

    acertos = sum(
        r["exata"] for r in validacao
    )

    print("\nReproducao da validacao:", acertos, "/48")

    assert acertos == 40

    candidatas = []

    grade = [i / 20 for i in range(21)]

    for p in grade:

        for m in grade:

            politica = {
                "limite_p": p,
                "limite_m": m,
                "bloquear_tudo": False
            }

            aceitas = [
                r for r in validacao
                if aceitar(r, politica)
                and r["eos"]
                and r.get("resposta", "").strip()
            ]

            corretas = sum(
                r["exata"] for r in aceitas
            )

            externas_aceitas = sum(
                aceitar(r, politica)
                for r in externas
            )

            if (
                corretas == len(aceitas)
                and externas_aceitas == 0
            ):

                candidatas.append({
                    **politica,
                    "acertos_calibracao": corretas
                })

    if candidatas:

        politica = max(
            candidatas,
            key=lambda r: (
                r["acertos_calibracao"],
                -r["limite_p"],
                -r["limite_m"]
            )
        )

    else:

        politica = {
            "limite_p": 1.0,
            "limite_m": 1.0,
            "bloquear_tudo": True,
            "acertos_calibracao": 0
        }

    politica.update({
        "sha256_decoder": sha256(DECODER),
        "sha256_classificador": sha256(LEXICAL),
        "sha256_validacao": sha256(
            V05 / "validacao.jsonl"
        ),
        "sha256_calibracao_externa": sha256(
            V04 / "calibracao_externa.jsonl"
        )
    })

    if POLITICA.exists():

        anterior = json.loads(
            POLITICA.read_text(encoding="utf-8")
        )

        if anterior != politica:
            raise RuntimeError(
                "Politica existente diferente da nova"
            )

    else:

        POLITICA.write_text(
            json.dumps(politica, indent=2),
            encoding="utf-8"
        )

    print("\n--- POLITICA CONGELADA ---")

    for chave, valor in politica.items():
        print(chave, ":", valor)

    # =================================
    # REGRESSAO NOS TESTES HISTORICOS
    # =================================

    # A v04 ja foi avaliada anteriormente.
    # Esta etapa nao e um novo teste independente.

    aeris = AerisV05()

    internos = carregar(
        V04, "teste_dominio"
    )

    externos = carregar(
        V04, "teste_externo"
    )

    resultados = []

    inicio = time.perf_counter()

    for interno, conjunto in [
        (True, internos),
        (False, externos)
    ]:

        for item in conjunto:

            resultado = aeris.gerar(
                item["pergunta"]
            )

            exata = (
                interno
                and not resultado["abstencao"]
                and resultado["resposta"]
                == item["resposta"]
            )

            resultados.append({
                "pergunta": item["pergunta"],
                "dentro_dominio": interno,
                "esperada": item["resposta"],
                **resultado,
                "exata": exata
            })

    total_interno = len(internos)

    aceitas = [
        r for r in resultados
        if r["dentro_dominio"]
        and not r["abstencao"]
    ]

    corretas = sum(
        r["exata"] for r in aceitas
    )

    rejeitadas_externas = sum(
        not r["dentro_dominio"]
        and r["abstencao"]
        for r in resultados
    )

    resumo = {
        "validacao_exata_sem_abstencao": acertos,
        "calibracao_corretas_liberadas":
            politica["acertos_calibracao"],
        "perguntas_dominio": total_interno,
        "respostas_aceitas": len(aceitas),
        "respostas_corretas": corretas,
        "respostas_incorretas": len(aceitas) - corretas,
        "cobertura": len(aceitas) / total_interno,
        "acuracia_seletiva": (
            corretas / len(aceitas)
            if aceitas else None
        ),
        "externas_rejeitadas": rejeitadas_externas,
        "total_externas": len(externos),
        "taxa_rejeicao_externa":
            rejeitadas_externas / len(externos),
        "duracao_regressao_segundos":
            time.perf_counter() - inicio
    }

    saida = RAIZ / "docs/linguagem" / (
        "avaliacao_v05_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    saida.mkdir(
        parents=True,
        exist_ok=False
    )

    arquivo = saida / "avaliacao.json"

    arquivo.write_text(
        json.dumps({
            "natureza": "regressao_historica",
            "politica": politica,
            "resumo": resumo,
            "resultados": resultados
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "AERIS_V05_Avaliacao_Abstencao"
    )

    with mlflow.start_run(
        run_name="calibracao_regressao_v05"
    ):

        mlflow.log_params(politica)

        mlflow.log_metrics({
            k: v for k, v in resumo.items()
            if v is not None
        })

        mlflow.log_artifact(str(arquivo))
        mlflow.log_artifact(str(POLITICA))

    print("\n--- RESULTADO FINAL ---")

    for chave, valor in resumo.items():
        print(chave, ":", valor)

    print("Politica:", POLITICA)
    print("Relatorio:", arquivo)


def interativo():

    aeris = AerisV05()

    print("\n--- AERIS V05 ---")
    print("48 conceitos disponiveis.")
    print("Digite sair para encerrar.")

    while True:

        pergunta = input("\nVoce: ").strip()

        if pergunta.casefold() == "sair":
            break

        resultado = aeris.gerar(pergunta)

        print("AERIS:", resultado["resposta"])


if __name__ == "__main__":

    torch.set_num_threads(4)

    if "--avaliar" in sys.argv:
        avaliar()
    else:
        interativo()
