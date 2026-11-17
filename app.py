import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

CENARIOS = ["Cenário 1", "Cenário 2", "Cenário 3"]
CORES = ["#8B3657", "#33587E", "#457269"]
EXEMPLO = "Gere três cenários para 18 °C e vento de 2 m/s."
INSTRUCAO = (
    f"Para começar, envie a temperatura e o vento juntos. "
    f"Você pode escrever **{EXEMPLO}** "
    "Depois, envie só a condição que deseja alterar."
)

st.set_page_config(page_title="AERIS")
st.title("AERIS")

arquivo_modelo = (
    Path(__file__).resolve().parent / "models" / "aeris_cvae_lambda3.npz"
)

if not arquivo_modelo.is_file():
    st.error("Coloque o modelo exportado em models/aeris_cvae_lambda3.npz.")
    st.stop()

with np.load(arquivo_modelo, allow_pickle=False) as pacote:
    modelo = {nome: pacote[nome] for nome in pacote.files}

estacao = modelo["estacao"].item()
st.caption(f"{estacao} · Cenários simulados de PM2,5 em 24 horas")

estado = st.session_state
if "mensagens_aeris" not in estado:
    estado["mensagens_aeris"] = [{"papel": "assistant", "texto": INSTRUCAO}]


def gerar_simulacao(temperatura, vento, z=None):
    if not np.isfinite([temperatura, vento]).all() or vento < 0:
        raise ValueError("Informe uma temperatura válida e um vento de 0 m/s ou mais.")

    if z is None:
        z = np.random.default_rng().normal(
            size=(len(CENARIOS), int(modelo["n_latente"].item()))
        )

    condicao = np.array([[temperatura, vento]], dtype=float)
    c = (condicao - modelo["media_clima"]) / modelo["escala_clima"]
    c = np.repeat(c, repeats=len(z), axis=0)

    entrada = np.concatenate((z, c), axis=1)
    oculta = np.tanh(entrada @ modelo["W_dec"] + modelo["b_dec"])
    saida = oculta @ modelo["W_saida"] + modelo["b_saida"]
    curvas = np.maximum(
        np.expm1(saida * modelo["escala_pm25"] + modelo["media_pm25"]), 0
    )

    if not np.isfinite(curvas).all():
        raise ValueError("Experimente outros valores de temperatura e vento.")

    return {
        "temperatura": temperatura,
        "vento": vento,
        "z": z,
        "curvas": curvas,
    }


def descrever(simulacao):
    temperatura = f"{simulacao['temperatura']:g}".replace(".", ",")
    vento = f"{simulacao['vento']:g}".replace(".", ",")
    return f"{temperatura} °C e vento de {vento} m/s"


def mostrar_grafico(simulacao):
    curvas = simulacao["curvas"]
    tabela = pd.DataFrame(curvas.T, columns=CENARIOS)
    tabela.insert(0, "Hora", np.arange(curvas.shape[1]))
    st.line_chart(
        tabela,
        x="Hora",
        y=CENARIOS,
        x_label="Hora do dia",
        y_label="PM2,5 (µg/m³)",
        color=CORES,
    )


def tabela_picos(simulacao, base=None):
    curvas = simulacao["curvas"]
    picos = curvas.max(axis=1)
    horas = curvas.argmax(axis=1)

    if base is None:
        return pd.DataFrame({
            "Cenário": CENARIOS,
            "Pico (µg/m³)": picos,
            "Hora do pico": horas,
        }).round(2)

    curvas_anteriores = base["curvas"]
    picos_anteriores = curvas_anteriores.max(axis=1)

    return pd.DataFrame({
        "Cenário": CENARIOS,
        "Pico anterior (µg/m³)": picos_anteriores,
        "Hora anterior": curvas_anteriores.argmax(axis=1),
        "Novo pico (µg/m³)": picos,
        "Nova hora": horas,
        "Novo − anterior (µg/m³)": picos - picos_anteriores,
    }).round(2)


def ler_condicoes(texto):
    numero = r"(?<![\d.,+\-])([+-]?\d+(?:[.,]\d+)?)"
    padroes = {
        "temperatura": numero + r"\s*(?:°\s*C|graus(?:\s+Celsius)?)\b",
        "vento": numero + r"\s*m\s*/\s*s\b",
    }

    condicoes = {}
    for nome, padrao in padroes.items():
        valores = re.findall(padrao, texto.replace("−", "-"), flags=re.I)
        if len(valores) > 1:
            raise ValueError("Envie um valor de cada condição por mensagem.")
        if valores:
            condicoes[nome] = float(valores[0].replace(",", "."))

    return condicoes


def responder(texto):
    ultima_rodada = estado.get("ultima_rodada", {})
    anterior = ultima_rodada.get("simulacao")

    try:
        condicoes = ler_condicoes(texto)

        if not condicoes:
            if anterior is not None and re.search(r"\bpicos?\b", texto, re.I):
                return ultima_rodada
            return {"texto": INSTRUCAO}

        if len(condicoes) == 1:
            if anterior is None:
                return {"texto": INSTRUCAO}

            base = anterior
            nova = gerar_simulacao(
                condicoes.get("temperatura", base["temperatura"]),
                condicoes.get("vento", base["vento"]),
                z=base["z"],
            )
            resposta = (
                f"Comparei **{descrever(base)}** com **{descrever(nova)}** "
                "usando os mesmos sorteios. Veja os picos e seus horários na tabela."
            )
        else:
            base = None
            nova = gerar_simulacao(**condicoes)
            resposta = f"Gerei três cenários para **{descrever(nova)}**."

    except ValueError as erro:
        return {"texto": str(erro)}

    rodada = {"texto": resposta, "simulacao": nova, "base": base}
    estado["ultima_rodada"] = rodada
    return rodada


aba_simulacao, aba_chat = st.tabs(
    ["Simulação", "Chat"], key="aba_aeris", on_change="rerun"
)

with aba_simulacao:
    temp_media, vento_medio = modelo["media_clima"]
    with st.form("condicoes"):
        coluna_temp, coluna_vento = st.columns(2)
        temperatura = coluna_temp.number_input(
            "Temperatura média (°C)",
            value=round(float(temp_media), 1),
            step=0.5,
        )
        vento = coluna_vento.number_input(
            "Velocidade média do vento (m/s)",
            min_value=0.0,
            value=round(float(vento_medio), 2),
            step=0.1,
        )
        gerar = st.form_submit_button("Gerar cenários", type="primary")

    if gerar:
        try:
            simulacao = gerar_simulacao(temperatura, vento)
        except ValueError as erro:
            st.error(str(erro))
        else:
            estado["simulacao_formulario"] = simulacao
            estado["ultima_rodada"] = {
                "texto": f"Picos da simulação para **{descrever(simulacao)}**.",
                "simulacao": simulacao,
            }

    simulacao = estado.get("simulacao_formulario")
    if simulacao is not None:
        st.caption(descrever(simulacao))
        mostrar_grafico(simulacao)

with aba_chat:
    area_mensagens = st.container()
    pedido = st.chat_input("Digite um pedido de simulação", key="pedido_aeris")
    mensagens = estado["mensagens_aeris"]

    if pedido:
        mensagens.append({"papel": "user", "texto": pedido})
        mensagens.append({"papel": "assistant", **responder(pedido)})

    with area_mensagens:
        for mensagem in mensagens:
            with st.chat_message(mensagem["papel"]):
                if mensagem["papel"] == "user":
                    st.text(mensagem["texto"])
                else:
                    st.markdown(mensagem["texto"])
                    sim = mensagem.get("simulacao")
                    if sim is not None:
                        mostrar_grafico(sim)
                        st.dataframe(
                            tabela_picos(sim, mensagem.get("base")),
                            hide_index=True,
                        )