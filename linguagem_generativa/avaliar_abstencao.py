from pathlib import Path
from datetime import datetime
from statistics import mean

import hashlib
import json
import os
import time

import torch
import mlflow

from inferencia_combinada import (
    AerisCombinada,
    CHECKPOINT_LEXICAL
)

from inferencia_conceitual import CHECKPOINT

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

torch.set_num_threads(4)

aeris = AerisCombinada()

GOLD = RAIZ / "data/linguagem/gold"

V03 = GOLD / "versao_03_conceitual"
V04 = GOLD / "versao_04_avaliacao"

# =====================================
# 1. INTEGRIDADE DOS DADOS
# =====================================

def sha256(caminho):

    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()


def carregar(pasta, conjunto):

    manifesto = json.loads(
        (pasta / "manifesto.json").read_text(
            encoding="utf-8-sig"
        )
    )

    caminho = pasta / f"{conjunto}.jsonl"

    bruto = caminho.read_bytes()

    assert hashlib.sha256(bruto).hexdigest() == (
        manifesto["conjuntos"][conjunto]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]


sha_decoder = sha256(CHECKPOINT)
sha_lexical = sha256(CHECKPOINT_LEXICAL)

# =====================================
# 2. AVALIACAO SEM ALTERAR OS PESOS
# =====================================

def avaliar_item(item, dentro_dominio):

    inicio = time.perf_counter()

    resultado = {
        "pergunta": item["pergunta"],
        "dentro_dominio": dentro_dominio,
        "conceito_esperado": item["conceito"],
        "resposta_esperada": item["resposta"],
        "entrada_valida": True,
        "resposta_exata": False,
        "conceito_correto": False
    }

    try:

        # Verifica se o prompt cabe no modelo.
        aeris.aeris.montar_prompt(
            item["pergunta"]
        )

        if dentro_dominio:

            previsao = aeris.gerar(
                item["pergunta"]
            )

        else:

            # Para entradas externas, basta
            # avaliar a decisao do classificador.

            previsao = aeris.identificar(
                item["pergunta"]
            )

        resultado.update(previsao)

        if dentro_dominio:

            resultado["conceito_correto"] = (
                previsao["conceito"]
                == item["conceito"]
            )

            resultado["resposta_exata"] = (
                previsao["resposta"].strip()
                == item["resposta"].strip()
            )

    except ValueError as erro:

        resultado.update({
            "entrada_valida": False,
            "probabilidade_conceito": 0.0,
            "margem_conceitual": 0.0,
            "resposta": "",
            "encerramento_eos": False,
            "erro": str(erro)
        })

    resultado["duracao_avaliacao"] = (
        time.perf_counter() - inicio
    )

    return resultado


def avaliar_conjunto(registros, dentro_dominio):

    return [
        avaliar_item(item, dentro_dominio)
        for item in registros
    ]


# =====================================
# 3. POLITICA DE ABSTENCAO
# =====================================

def aceitar(resultado, politica):

    if politica.get("bloquear_tudo", False):
        return False

    return (
        resultado["entrada_valida"]
        and resultado["probabilidade_conceito"]
            >= politica["limite_probabilidade"]
        and resultado["margem_conceitual"]
            >= politica["limite_margem"]
    )


def resposta_aceita(resultado, politica):

    if not aceitar(resultado, politica):
        return False

    if resultado["dentro_dominio"]:

        return (
            resultado.get("encerramento_eos", False)
            and bool(resultado.get("resposta", "").strip())
        )

    return True


# =====================================
# 4. CALIBRACAO
# =====================================

print("\n--- CALIBRACAO ---")

validacao = avaliar_conjunto(
    carregar(V03, "validacao"),
    dentro_dominio=True
)

externas_cal = avaliar_conjunto(
    carregar(V04, "calibracao_externa"),
    dentro_dominio=False
)

assert len(validacao) == 24
assert len(externas_cal) == 12

acertos_originais = sum(
    r["resposta_exata"]
    for r in validacao
)

print(
    "Reproducao da validacao:",
    acertos_originais, "/24"
)

assert acertos_originais == 22

# Busca em uma grade de limites.
# Nenhum dado de teste e carregado aqui.

grade = [
    i / 20 for i in range(21)
]

candidatas = []

for p in grade:

    for m in grade:

        politica = {
            "limite_probabilidade": p,
            "limite_margem": m,
            "bloquear_tudo": False
        }

        aceitas = [
            r for r in validacao
            if resposta_aceita(r, politica)
        ]

        corretas = sum(
            r["resposta_exata"]
            for r in aceitas
        )

        incorretas = (
            len(aceitas) - corretas
        )

        externas_aceitas = sum(
            aceitar(r, politica)
            for r in externas_cal
        )

        # Criterio conservador:
        # zero erros aceitos na calibracao.
        # Entre politicas elegiveis,
        # maximiza respostas corretas.

        if (
            incorretas == 0
            and externas_aceitas == 0
        ):

            candidatas.append({
                **politica,
                "corretas_aceitas": corretas,
                "incorretas_aceitas": incorretas,
                "externas_aceitas": externas_aceitas
            })

if candidatas:

    politica = max(
        candidatas,
        key=lambda r: (
            r["corretas_aceitas"],
            -r["limite_probabilidade"],
            -r["limite_margem"]
        )
    )

else:

    politica = {
        "limite_probabilidade": 1.0,
        "limite_margem": 1.0,
        "bloquear_tudo": True,
        "corretas_aceitas": 0,
        "incorretas_aceitas": 0,
        "externas_aceitas": 0
    }

politica.update({
    "sha256_decoder": sha_decoder,
    "sha256_classificador": sha_lexical,
    "sha256_validacao": sha256(
        V03 / "validacao.jsonl"
    ),
    "sha256_calibracao_externa": sha256(
        V04 / "calibracao_externa.jsonl"
    )
})

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "docs/linguagem"
    / f"abstencao_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

arquivo_politica = saida / "politica.json"

arquivo_politica.write_text(
    json.dumps(politica, indent=2),
    encoding="utf-8"
)

print("\n--- POLITICA CONGELADA ---")

for chave, valor in politica.items():
    print(chave, ":", valor)

# =====================================
# 5. TESTE RESERVADO
# =====================================

# Somente depois de congelar a politica
# os conjuntos de teste sao carregados.

print("\n--- TESTE DENTRO DO DOMINIO ---")

teste_dominio = avaliar_conjunto(
    carregar(V04, "teste_dominio"),
    dentro_dominio=True
)

assert len(teste_dominio) == 24

for item in teste_dominio:

    item["aceita"] = resposta_aceita(
        item, politica
    )

    print("\nPergunta:", item["pergunta"])

    if item["aceita"]:

        print("AERIS:", item["resposta"])
        print("Exata:", item["resposta_exata"])

    else:

        print("AERIS: Absteve-se de responder.")

    print(
        "Pontuacao:",
        round(item["probabilidade_conceito"], 4)
    )

    print(
        "Margem:",
        round(item["margem_conceitual"], 4)
    )

print("\n--- TESTE FORA DO DOMINIO ---")

teste_externo = avaliar_conjunto(
    carregar(V04, "teste_externo"),
    dentro_dominio=False
)

assert len(teste_externo) == 12

for item in teste_externo:

    item["aceita"] = aceitar(
        item, politica
    )

    print("\nPergunta:", item["pergunta"])

    print(
        "Decisao:",
        "ACEITA INDEVIDAMENTE"
        if item["aceita"]
        else "RECUSADA"
    )

    print(
        "Pontuacao:",
        round(item["probabilidade_conceito"], 4)
    )

# =====================================
# 6. METRICAS FINAIS
# =====================================

total = len(teste_dominio)

aceitas = [
    r for r in teste_dominio
    if r["aceita"]
]

corretas = sum(
    r["resposta_exata"]
    for r in aceitas
)

incorretas = len(aceitas) - corretas

externas_aceitas = sum(
    r["aceita"]
    for r in teste_externo
)

externas_recusadas = (
    len(teste_externo) - externas_aceitas
)

resumo = {
    "perguntas_dominio": total,
    "perguntas_externas": len(teste_externo),
    "acertos_sem_abstencao": sum(
        r["resposta_exata"]
        for r in teste_dominio
    ),
    "acuracia_sem_abstencao": sum(
        r["resposta_exata"]
        for r in teste_dominio
    ) / total,
    "respostas_aceitas": len(aceitas),
    "respostas_corretas_aceitas": corretas,
    "respostas_incorretas_aceitas": incorretas,
    "abstencoes_dominio": total - len(aceitas),
    "cobertura": len(aceitas) / total,
    "acuracia_seletiva": (
        corretas / len(aceitas)
        if aceitas else None
    ),
    "taxa_acerto_util": corretas / total,
    "externas_recusadas": externas_recusadas,
    "externas_aceitas_indevidamente":
        externas_aceitas,
    "taxa_rejeicao_externa":
        externas_recusadas / len(teste_externo),
    "acuracia_seletiva_global": (
        corretas / (len(aceitas) + externas_aceitas)
        if len(aceitas) + externas_aceitas
        else None
    ),
    "latencia_media_geracao_bruta_ms": mean(
        r["duracao_avaliacao"]
        for r in teste_dominio
    ) * 1000,
    "latencia_media_triagem_externa_ms": mean(
        r["duracao_avaliacao"]
        for r in teste_externo
    ) * 1000
}

# Verifica que os checkpoints nao mudaram.

assert sha256(CHECKPOINT) == sha_decoder
assert sha256(CHECKPOINT_LEXICAL) == sha_lexical

relatorio = {
    "politica": politica,
    "resumo": resumo,
    "calibracao_dominio": validacao,
    "calibracao_externa": externas_cal,
    "teste_dominio": teste_dominio,
    "teste_externo": teste_externo
}

arquivo = saida / "avaliacao.json"

arquivo.write_text(
    json.dumps(
        relatorio,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

# =====================================
# 7. MLFLOW
# =====================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Avaliacao_Abstencao"
)

with mlflow.start_run(
    run_name=f"abstencao_{identificador}"
) as run:

    mlflow.log_params({
        "sha256_decoder": sha_decoder,
        "sha256_classificador": sha_lexical,
        "limite_probabilidade":
            politica["limite_probabilidade"],
        "limite_margem":
            politica["limite_margem"],
        "bloquear_tudo":
            politica["bloquear_tudo"],
        "corpus_avaliacao": "versao_04_avaliacao",
        "sha256_teste_dominio": sha256(
            V04 / "teste_dominio.jsonl"
        ),
        "sha256_teste_externo": sha256(
            V04 / "teste_externo.jsonl"
        ),
        "novo_treinamento": False
    })

    mlflow.log_metrics({
        k: v
        for k, v in resumo.items()
        if v is not None
    })

    mlflow.log_artifacts(str(saida))

    print("\nMLflow Run ID:", run.info.run_id)

print("\n--- RESULTADO FINAL ---")

for chave, valor in resumo.items():
    print(chave, ":", valor)

print("\nCheckpoints preservados: OK")
print("Politica:", arquivo_politica)
print("Relatorio:", arquivo)
