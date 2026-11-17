from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AERIS")
st.title("AERIS")

arquivo_modelo = (
    Path(__file__).resolve().parent / "models" / "aeris_cvae_lambda3.npz"
)

if not arquivo_modelo.is_file():
    st.error("O modelo exportado deve estar em models/aeris_cvae_lambda3.npz.")
    st.stop()

with np.load(arquivo_modelo, allow_pickle=False) as pacote:
    modelo = {nome: pacote[nome] for nome in pacote.files}

estacao = modelo["estacao"].item()
st.caption(f"{estacao} · Cenários simulados de PM2,5 em 24 horas")

temp_media, vento_medio = modelo["media_clima"]

with st.form("condicoes"):
    coluna_temp, coluna_vento = st.columns(2)
    temperatura = coluna_temp.number_input(
        "Temperatura média (°C)", value=round(float(temp_media), 1), step=0.5
    )
    vento = coluna_vento.number_input(
        "Velocidade média do vento (m/s)",
        min_value=0.0,
        value=round(float(vento_medio), 2),
        step=0.1,
    )
    gerar = st.form_submit_button("Gerar cenários", type="primary")

if gerar:
    condicao = np.array([[temperatura, vento]], dtype=float)
    c = (condicao - modelo["media_clima"]) / modelo["escala_clima"]
    c = np.repeat(c, repeats=3, axis=0)

    # Cada vetor latente gera um cenário sob as mesmas condições.
    rng = np.random.default_rng()
    z = rng.normal(size=(3, int(modelo["n_latente"].item())))

    entrada = np.concatenate((z, c), axis=1)
    oculta = np.tanh(entrada @ modelo["W_dec"] + modelo["b_dec"])
    saida = oculta @ modelo["W_saida"] + modelo["b_saida"]
    curvas = np.maximum(
        np.expm1(saida * modelo["escala_pm25"] + modelo["media_pm25"]), 0
    )

    nomes = ["Cenário 1", "Cenário 2", "Cenário 3"]
    tabela = pd.DataFrame(curvas.T, columns=nomes)
    tabela.insert(0, "Hora", np.arange(curvas.shape[1]))

    st.line_chart(
        tabela,
        x="Hora",
        y=nomes,
        x_label="Hora do dia",
        y_label="PM2,5 (µg/m³)",
        color=["#8B3657", "#33587E", "#457269"],
    )
    