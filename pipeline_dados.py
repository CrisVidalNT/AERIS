
from pathlib import Path

import numpy as np
import pandas as pd

PASTA = Path(__file__).resolve().parent

BRONZE = PASTA / "data" / "raw"
SILVER = PASTA / "data" / "silver"
GOLD = PASTA / "data" / "gold"

ESTACAO = "Aotizhongxin"
VARIAVEIS = ["PM2.5", "TEMP", "WSPM"]

print("\n--- PIPELINE DE DADOS AERIS ---")

# ==========================================
# CAMADA BRONZE
# ==========================================

arquivos = sorted(BRONZE.rglob("*.csv"))

assert len(arquivos) == 12

total_registros = sum(
    len(pd.read_csv(arquivo, usecols=["year"]))
    for arquivo in arquivos
)

arquivo_estacao = next(
    arquivo for arquivo in arquivos
    if ESTACAO in arquivo.name
)

df = pd.read_csv(arquivo_estacao)

assert df["station"].dropna().unique().tolist() == [ESTACAO]

print("\n--- BRONZE ---")
print("Arquivos encontrados:", len(arquivos))
print("Registros totais:", total_registros)
print("Estacao selecionada:", ESTACAO)
print("Registros da estacao:", len(df))

# ==========================================
# CAMADA SILVER
# ==========================================

df["data_hora"] = pd.to_datetime(
    df[["year", "month", "day", "hour"]]
)

df = df.sort_values("data_hora").reset_index(drop=True)

leituras = df[["data_hora", *VARIAVEIS]].copy()

leituras[VARIAVEIS] = leituras[VARIAVEIS].apply(
    pd.to_numeric, errors="coerce"
)

validas = (
    leituras["data_hora"].notna()
    & np.isfinite(
        leituras[VARIAVEIS].to_numpy(dtype=float)
    ).all(axis=1)
    & leituras["PM2.5"].ge(0)
    & leituras["WSPM"].ge(0)
)

leituras = (
    leituras.loc[validas]
    .drop_duplicates()
    .copy()
)

leituras["data"] = leituras["data_hora"].dt.normalize()
leituras["hora"] = leituras["data_hora"].dt.hour
leituras["estacao"] = ESTACAO

print("\n--- SILVER ---")
print("Registros validos:", len(leituras))
print("Registros removidos:", len(df) - len(leituras))
print("Valores ausentes:", leituras.isna().sum().sum())

# ==========================================
# CAMADA GOLD
# ==========================================

horas_por_dia = leituras.groupby("data")["hora"].agg(
    registros="size",
    horas_distintas="nunique"
)

dias_completos = horas_por_dia.query(
    "registros == 24 and horas_distintas == 24"
).index

leituras_completas = leituras.loc[
    leituras["data"].isin(dias_completos)
]

curvas_diarias = (
    leituras_completas.pivot(
        index="data",
        columns="hora",
        values="PM2.5"
    )
    .sort_index()
    .reindex(columns=range(24))
)

meteorologia_diaria = (
    leituras_completas.groupby("data")[["TEMP", "WSPM"]]
    .mean()
    .reindex(curvas_diarias.index)
)

datas = curvas_diarias.index.to_numpy(
    dtype="datetime64[D]"
)

pm25 = curvas_diarias.to_numpy(dtype=float)

clima = meteorologia_diaria.to_numpy(dtype=float)

# ==========================================
# VALIDAR CONTRA OS DADOS ORIGINAIS DO CVAE
# ==========================================

arquivo_original = (
    PASTA / "data" / "processed"
    / "aeris_dias_completos.npz"
)

with np.load(
    arquivo_original, allow_pickle=False
) as original:

    np.testing.assert_array_equal(
        datas, original["datas"]
    )

    np.testing.assert_array_equal(
        pm25, original["pm25"]
    )

    np.testing.assert_allclose(
        clima, original["clima"],
        rtol=1e-12, atol=1e-12
    )

    assert ESTACAO == original["estacao"].item()

assert np.isfinite(pm25).all()
assert np.isfinite(clima).all()
assert (pm25 >= 0).all()
assert (clima[:, 1] >= 0).all()

# ==========================================
# PARTICIONAMENTO CRONOLOGICO
# ==========================================

total = len(datas)

corte_validacao = int(0.70 * total)
corte_teste = int(0.85 * total)

gold = pd.DataFrame(
    pm25,
    columns=[
        f"pm25_h{hora:02d}"
        for hora in range(24)
    ]
)

gold.insert(0, "data", pd.to_datetime(datas).astype("datetime64[ms]"))
gold.insert(1, "estacao", ESTACAO)

gold["temperatura_media"] = clima[:, 0]
gold["vento_medio"] = clima[:, 1]

gold["particao"] = (
    ["treino"] * corte_validacao
    + ["validacao"] * (
        corte_teste - corte_validacao
    )
    + ["teste"] * (total - corte_teste)
)

# ==========================================
# EXPORTACAO PARQUET
# ==========================================

SILVER.mkdir(parents=True, exist_ok=True)
GOLD.mkdir(parents=True, exist_ok=True)

arquivo_silver = SILVER / "aeris_horario.parquet"
arquivo_gold = GOLD / "aeris_diario.parquet"

leituras.to_parquet(
    arquivo_silver,
    engine="pyarrow",
    compression="snappy",
    index=False
)

gold.to_parquet(
    arquivo_gold,
    engine="pyarrow",
    compression="snappy",
    index=False
)

# Conferir a leitura dos arquivos exportados

pd.testing.assert_frame_equal(
    leituras.reset_index(drop=True),
    pd.read_parquet(arquivo_silver)
)

pd.testing.assert_frame_equal(
    gold,
    pd.read_parquet(arquivo_gold)
)

print("\n--- GOLD ---")
print("Dias completos:", total)
print("Matriz PM2.5:", pm25.shape)
print("Matriz meteorologica:", clima.shape)
print("\nParticoes:")
print(gold["particao"].value_counts())

print("\n--- VALIDACAO DE QUALIDADE ---")
print("Datas: OK")
print("Curvas PM2.5: OK")
print("Condicoes meteorologicas: OK")
print("Leitura dos arquivos Parquet: OK")
print("Correspondencia com os dados do CVAE: OK")

print("\n--- ARQUIVOS GERADOS ---")
print(arquivo_silver)
print(arquivo_gold)

print("\nPIPELINE CONCLUIDO COM SUCESSO!")
