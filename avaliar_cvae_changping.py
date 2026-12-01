from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

PASTA = Path(__file__).resolve().parent

SEMENTE = 42
AMOSTRAS_POR_DIA = 16
ESTACAO = "Changping"

rng = np.random.default_rng(SEMENTE)
rng_baseline = np.random.default_rng(SEMENTE)

print("\n--- AVALIACAO ESPACIAL DO CVAE ---")

# ==========================================
# CARREGAR MODELO CONGELADO
# ==========================================

arquivo_modelo = (
    PASTA / "models/aeris_cvae_lambda3.npz"
)

with np.load(
    arquivo_modelo, allow_pickle=False
) as arquivo:
    modelo = {k: arquivo[k] for k in arquivo.files}

hash_modelo = hashlib.sha256(
    arquivo_modelo.read_bytes()
).hexdigest()

print("Estacao de treinamento:", modelo["estacao"].item())
print("Estacao de avaliacao:", ESTACAO)
print("Lambda temporal:", modelo["peso_temporal"].item())

# ==========================================
# DEFINIR JANELA TEMPORAL DE TESTE
# ==========================================

with np.load(
    PASTA / "data/processed/aeris_dias_completos.npz",
    allow_pickle=False
) as original:

    datas_originais = original["datas"]

    corte_treino = int(0.70 * len(datas_originais))
    corte_teste = int(0.85 * len(datas_originais))

    inicio_teste = pd.Timestamp(
        datas_originais[corte_teste]
    )

    fim_teste = pd.Timestamp(datas_originais[-1])

    treino_pm25 = original["pm25"][:corte_treino]
    treino_clima = original["clima"][:corte_treino]

print("Inicio do teste:", inicio_teste.date())
print("Fim do teste:", fim_teste.date())

# ==========================================
# PREPARAR DADOS DE CHANGPING
# ==========================================

arquivo = next(
    (PASTA / "data/raw").rglob("*Changping*.csv")
)

df = pd.read_csv(arquivo)

assert df["station"].dropna().unique().tolist() == [ESTACAO]

df["data_hora"] = pd.to_datetime(
    df[["year", "month", "day", "hour"]]
)

variaveis = ["PM2.5", "TEMP", "WSPM"]

df = df[["data_hora", *variaveis]].copy()

df[variaveis] = df[variaveis].apply(
    pd.to_numeric, errors="coerce"
)

validas = (
    df["data_hora"].notna()
    & np.isfinite(
        df[variaveis].to_numpy(dtype=float)
    ).all(axis=1)
    & df["PM2.5"].ge(0)
    & df["WSPM"].ge(0)
)

df = df.loc[validas].drop_duplicates().copy()

df["data"] = df["data_hora"].dt.normalize()
df["hora"] = df["data_hora"].dt.hour

df = df.loc[
    df["data"].between(inicio_teste, fim_teste)
]

contagem = df.groupby("data")["hora"].agg(
    registros="size",
    horas_distintas="nunique"
)

dias_validos = contagem.query(
    "registros == 24 and horas_distintas == 24"
).index

df = df.loc[df["data"].isin(dias_validos)]

curvas = (
    df.pivot(
        index="data",
        columns="hora",
        values="PM2.5"
    )
    .sort_index()
    .reindex(columns=range(24))
)

meteorologia = (
    df.groupby("data")[["TEMP", "WSPM"]]
    .mean()
    .reindex(curvas.index)
)

reais = curvas.to_numpy(dtype=float)
clima = meteorologia.to_numpy(dtype=float)

assert len(reais) > 0
assert np.isfinite(reais).all()
assert np.isfinite(clima).all()

print("\nDias completos de Changping:", len(reais))
print("Matriz observada:", reais.shape)

# ==========================================
# GERAR CENARIOS SINTETICOS
# ==========================================

condicoes = np.repeat(
    clima, AMOSTRAS_POR_DIA, axis=0
)

c = (
    condicoes - modelo["media_clima"]
) / modelo["escala_clima"]

z = rng.normal(
    size=(
        len(condicoes),
        int(modelo["n_latente"].item())
    )
)

entrada = np.concatenate((z, c), axis=1)

oculta = np.tanh(
    entrada @ modelo["W_dec"]
    + modelo["b_dec"]
)

saida = (
    oculta @ modelo["W_saida"]
    + modelo["b_saida"]
)

gerados = np.maximum(
    np.expm1(
        saida * modelo["escala_pm25"]
        + modelo["media_pm25"]
    ),
    0
)

assert np.isfinite(gerados).all()
assert gerados.shape[1] == 24

print("Cenarios sinteticos:", len(gerados))

# ==========================================
# REFERENCIA HISTORICA
# ==========================================

indices = rng_baseline.integers(
    0, len(treino_pm25),
    size=len(gerados)
)

baseline = treino_pm25[indices]

# ==========================================
# INDICADORES ESTATISTICOS
# ==========================================

def calcular_indicadores(dados):

    medias = dados.mean(axis=1)
    picos = dados.max(axis=1)

    variacoes = np.abs(
        np.diff(dados, axis=1)
    ).mean(axis=1)

    return {
        "media_diaria_mediana":
            float(np.median(medias)),
        "media_diaria_p90":
            float(np.percentile(medias, 90)),
        "pico_diario_mediana":
            float(np.median(picos)),
        "pico_diario_p90":
            float(np.percentile(picos, 90)),
        "variacao_horaria_mediana":
            float(np.median(variacoes)),
        "variacao_horaria_p90":
            float(np.percentile(variacoes, 90))
    }


metricas_reais = calcular_indicadores(reais)
metricas_cvae = calcular_indicadores(gerados)
metricas_baseline = calcular_indicadores(baseline)

resultados = {}

vitorias_cvae = 0

print("\n--- COMPARACAO DOS INDICADORES ---")

for nome, real in metricas_reais.items():

    cvae = metricas_cvae[nome]
    ref = metricas_baseline[nome]

    erro_cvae = abs(cvae - real)
    erro_ref = abs(ref - real)

    vitorias_cvae += int(erro_cvae < erro_ref)

    resultados[nome] = {
        "observado": real,
        "cvae": cvae,
        "baseline": ref,
        "distancia_cvae": erro_cvae,
        "distancia_baseline": erro_ref
    }

    print(f"\n{nome}")
    print(f"Observado: {real:.2f}")
    print(f"CVAE: {cvae:.2f}")
    print(f"Baseline: {ref:.2f}")
    print(f"Distancia CVAE: {erro_cvae:.2f}")
    print(f"Distancia baseline: {erro_ref:.2f}")

# ==========================================
# VERIFICAR EXTRAPOLACAO METEOROLOGICA
# ==========================================

fora = (
    (clima < treino_clima.min(axis=0))
    | (clima > treino_clima.max(axis=0))
).any(axis=1)

print("\n--- GENERALIZACAO ESPACIAL ---")

print(
    "Indicadores em que CVAE superou baseline:",
    vitorias_cvae, "de", len(resultados)
)

print(
    "Dias fora da faixa meteorologica de treino:",
    int(fora.sum())
)

# ==========================================
# SALVAR EVIDENCIAS
# ==========================================

relatorio = {
    "estacao_treinamento": modelo["estacao"].item(),
    "estacao_avaliacao": ESTACAO,
    "inicio_teste": str(inicio_teste.date()),
    "fim_teste": str(fim_teste.date()),
    "dias_avaliados": len(reais),
    "cenarios_gerados": len(gerados),
    "amostras_por_dia": AMOSTRAS_POR_DIA,
    "semente": SEMENTE,
    "lambda_temporal": float(
        modelo["peso_temporal"].item()
    ),
    "sha256_modelo": hash_modelo,
    "dias_fora_faixa_meteorologica": int(fora.sum()),
    "indicadores_superiores_baseline": vitorias_cvae,
    "indicadores": resultados
}

destino = (
    PASTA / "docs/avaliacao_espacial_cvae.json"
)

destino.write_text(
    json.dumps(relatorio, indent=4),
    encoding="utf-8"
)

assert hashlib.sha256(
    arquivo_modelo.read_bytes()
).hexdigest() == hash_modelo

print("\nIntegridade do modelo: OK")
print("Relatorio:", destino)
print("\nAVALIACAO CONCLUIDA!")
