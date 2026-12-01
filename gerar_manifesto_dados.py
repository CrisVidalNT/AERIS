
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd

PASTA = Path(__file__).resolve().parent


def identificar_arquivo(arquivo):

    return {
        "caminho": arquivo.relative_to(PASTA).as_posix(),
        "tamanho_bytes": arquivo.stat().st_size,
        "sha256": hashlib.sha256(
            arquivo.read_bytes()
        ).hexdigest()
    }


def identificar_camada(pasta, extensao):

    arquivos = sorted(pasta.rglob(f"*.{extensao}"))

    if not arquivos:
        raise FileNotFoundError(pasta)

    return {
        "formato": extensao,
        "quantidade_arquivos": len(arquivos),
        "tamanho_total_bytes": sum(
            arquivo.stat().st_size
            for arquivo in arquivos
        ),
        "arquivos": [
            identificar_arquivo(arquivo)
            for arquivo in arquivos
        ]
    }


bronze = identificar_camada(
    PASTA / "data" / "raw", "csv"
)

silver = identificar_camada(
    PASTA / "data" / "silver", "parquet"
)

gold = identificar_camada(
    PASTA / "data" / "gold", "parquet"
)

processed = identificar_camada(
    PASTA / "data" / "processed", "npz"
)

arquivos_bronze = sorted(
    (PASTA / "data" / "raw").rglob("*.csv")
)

total_bronze = sum(
    len(pd.read_csv(a, usecols=["year"]))
    for a in arquivos_bronze
)

arquivo_estacao = next(
    a for a in arquivos_bronze
    if "Aotizhongxin" in a.name
)

registros_estacao = len(pd.read_csv(arquivo_estacao))

df_silver = pd.read_parquet(
    PASTA / "data/silver/aeris_horario.parquet"
)

df_gold = pd.read_parquet(
    PASTA / "data/gold/aeris_diario.parquet"
)

bronze["registros"] = total_bronze

silver["registros"] = len(df_silver)

silver["registros_removidos"] = (
    registros_estacao - len(df_silver)
)

silver["valores_ausentes"] = int(
    df_silver.isna().sum().sum()
)

gold["dias_completos"] = len(df_gold)

gold["particoes"] = {
    str(nome): int(valor)
    for nome, valor in
    df_gold["particao"].value_counts().items()
}

gold["valores_ausentes"] = int(
    df_gold.isna().sum().sum()
)

manifesto = {

    "projeto": "AERIS 2.0",

    "versao_manifesto": "1.0",

    "gerado_em_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "fonte": {
        "dataset": "Beijing Multi-Site Air Quality",
        "autor": "Song Chen",
        "ano": 2017,
        "repositorio": "UCI Machine Learning Repository",
        "doi": "10.24432/C5RK5G",
        "url": "https://doi.org/10.24432/C5RK5G",
        "licenca": "CC BY 4.0",
        "url_licenca":
            "https://creativecommons.org/licenses/by/4.0/",
        "periodo_inicio": "2013-03-01",
        "periodo_fim": "2017-02-28",
        "frequencia_original": "Horaria",
        "estacoes": 12
    },

    "escopo_modelagem": {
        "estacao": "Aotizhongxin",
        "registros_originais": registros_estacao,
        "alvo": "PM2.5",
        "unidade_alvo": "ug/m3",
        "condicoes": {
            "TEMP": "Temperatura em graus Celsius",
            "WSPM": "Velocidade do vento em m/s"
        },
        "horas_por_cenario": 24,
        "imputacao": False,
        "particionamento": "Cronologico"
    },

    "camadas": {
        "bronze": bronze,
        "silver": silver,
        "gold": gold,
        "processed_compatibilidade_cvae": processed
    },

    "big_data_5vs": {
        "volume":
            f"{total_bronze} registros horarios.",
        "velocidade":
            "Frequencia horaria e processamento em lote.",
        "variedade":
            "Dados ambientais, meteorologicos e temporais.",
        "veracidade":
            "Limpeza, validacao, controle de qualidade e hashes.",
        "valor":
            "Geracao de cenarios sinteticos de qualidade do ar."
    },

    "governanca": {
        "versionamento_codigo": "Git",
        "versionamento_dados": "DVC",
        "rastreamento_experimentos": "MLflow",
        "armazenamento_dvc": "Remote local",
        "pipeline": "pipeline_dados.py"
    },

    "limitacoes": [
        "Volume moderado de dados.",
        "Processamento em lote, sem streaming.",
        "Modelagem restrita a uma estacao.",
        "Dados historicos, sem monitoramento em tempo real.",
        "Remocao de dias incompletos pode introduzir vies.",
        "Cenarios sinteticos nao sao previsoes exatas.",
        "Armazenamento DVC local, sem acesso remoto externo."
    ]
}

destino = PASTA / "docs" / "manifesto_dados.json"

destino.parent.mkdir(
    parents=True, exist_ok=True
)

destino.write_text(
    json.dumps(
        manifesto,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n--- MANIFESTO DE DADOS AERIS ---")
print("Fonte:", manifesto["fonte"]["dataset"])
print("Licenca:", manifesto["fonte"]["licenca"])
print("Registros Bronze:", total_bronze)
print("Registros Silver:", len(df_silver))
print("Dias Gold:", len(df_gold))
print("Particoes:", gold["particoes"])

print("\nArquivos identificados por SHA-256:")

for nome, camada in manifesto["camadas"].items():
    print(nome, ":", camada["quantidade_arquivos"])

print("\nManifesto salvo em:")
print(destino)

print("\nMANIFESTO GERADO COM SUCESSO!")
