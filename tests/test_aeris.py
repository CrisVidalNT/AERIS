
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

import servidor_aeris
from servidor_aeris import app

from responder_chat import (
    responder,
    identificar_com_transformer,
    checkpoint
)

PASTA = Path(__file__).resolve().parents[1]

client = TestClient(app)


# ==========================================
# TESTES DA API
# ==========================================

def test_health_check():

    resposta = client.get("/health")

    assert resposta.status_code == 200
    assert resposta.json()["status"] == "ok"
    assert resposta.json()["chat"] == "carregado"

    assert all(
        resposta.json()["componentes"].values()
    )


def test_health_indisponivel(monkeypatch, tmp_path):

    monkeypatch.setattr(
        servidor_aeris, "PASTA", tmp_path
    )

    resposta = client.get("/health")

    assert resposta.status_code == 503


def test_interface():

    resposta = client.get("/")

    assert resposta.status_code == 200
    assert "text/html" in resposta.headers["content-type"]


def test_api_chat():

    resposta = client.post(
        "/api/chat",
        json={"pergunta": "Explique o PM2,5"}
    )

    assert resposta.status_code == 200

    dados = resposta.json()

    assert isinstance(dados["resposta"], str)
    assert len(dados["resposta"]) > 0
    assert dados["metodo"] == "Transformer"


@pytest.mark.parametrize(
    "entrada",
    [
        {},
        {"pergunta": ""},
        {"pergunta": "a" * 301}
    ]
)
def test_api_entrada_invalida(entrada):

    resposta = client.post(
        "/api/chat",
        json=entrada
    )

    assert resposta.status_code == 422


# ==========================================
# TESTES DO TRANSFORMER E CHAT
# ==========================================

def test_checkpoint_transformer():

    assert checkpoint["epoca"] == 23
    assert len(checkpoint["rotulos"]) == 9
    assert len(checkpoint["vocabulario"]) == 38


def test_classificacao_transformer():

    intencao, confianca = (
        identificar_com_transformer(
            "PM2,5 e poluicao?"
        )
    )

    assert intencao in checkpoint["rotulos"]
    assert 0 <= confianca <= 1


def test_chat_fora_do_dominio():

    resposta, metodo = responder(
        "Qual a capital da Franca?"
    )

    assert metodo == "limite de dominio"
    assert len(resposta) > 0


# ==========================================
# TESTES DO CVAE
# ==========================================

def gerar_curva_cvae(semente):

    arquivo = (
        PASTA / "models"
        / "aeris_cvae_lambda3.npz"
    )

    with np.load(
        arquivo, allow_pickle=False
    ) as modelo:

        condicoes = np.array([[25.0, 3.0]])

        c = (
            condicoes - modelo["media_clima"]
        ) / modelo["escala_clima"]

        rng = np.random.default_rng(semente)

        z = rng.normal(
            size=(
                1,
                int(modelo["n_latente"].item())
            )
        )

        entrada = np.concatenate(
            (z, c), axis=1
        )

        oculta = np.tanh(
            entrada @ modelo["W_dec"]
            + modelo["b_dec"]
        )

        saida = (
            oculta @ modelo["W_saida"]
            + modelo["b_saida"]
        )

        curva = np.expm1(
            saida * modelo["escala_pm25"]
            + modelo["media_pm25"]
        )

        return np.maximum(curva, 0)


def test_cvae_dimensao():

    curva = gerar_curva_cvae(42)

    assert curva.shape == (1, 24)


def test_cvae_valores_validos():

    curva = gerar_curva_cvae(42)

    assert np.isfinite(curva).all()
    assert (curva >= 0).all()


def test_cvae_reprodutibilidade():

    curva1 = gerar_curva_cvae(42)
    curva2 = gerar_curva_cvae(42)

    np.testing.assert_array_equal(
        curva1, curva2
    )


def test_cvae_diversidade():

    curva1 = gerar_curva_cvae(42)
    curva2 = gerar_curva_cvae(43)

    assert not np.allclose(
        curva1, curva2
    )


# ==========================================
# TESTES DE QUALIDADE DOS DADOS
# ==========================================

def test_camada_silver():

    dados = pd.read_parquet(
        PASTA / "data/silver/aeris_horario.parquet"
    )

    assert len(dados) == 34119
    assert not dados.isna().any().any()
    assert (dados["PM2.5"] >= 0).all()
    assert (dados["WSPM"] >= 0).all()


def test_camada_gold():

    dados = pd.read_parquet(
        PASTA / "data/gold/aeris_diario.parquet"
    )

    assert len(dados) == 1255
    assert not dados.isna().any().any()
    assert dados["data"].is_unique
    assert dados["data"].is_monotonic_increasing

    colunas_pm25 = [
        f"pm25_h{hora:02d}"
        for hora in range(24)
    ]

    curvas = dados[colunas_pm25].to_numpy()

    assert curvas.shape == (1255, 24)
    assert np.isfinite(curvas).all()
    assert (curvas >= 0).all()


def test_particionamento_cronologico():

    dados = pd.read_parquet(
        PASTA / "data/gold/aeris_diario.parquet"
    )

    treino = dados[
        dados["particao"] == "treino"
    ]

    validacao = dados[
        dados["particao"] == "validacao"
    ]

    teste = dados[
        dados["particao"] == "teste"
    ]

    assert len(treino) == 878
    assert len(validacao) == 188
    assert len(teste) == 189

    assert treino["data"].max() < validacao["data"].min()
    assert validacao["data"].max() < teste["data"].min()


def test_equivalencia_gold_cvae():

    dados = pd.read_parquet(
        PASTA / "data/gold/aeris_diario.parquet"
    )

    colunas = [
        f"pm25_h{hora:02d}"
        for hora in range(24)
    ]

    with np.load(
        PASTA / "data/processed/aeris_dias_completos.npz",
        allow_pickle=False
    ) as original:

        np.testing.assert_array_equal(
            dados["data"].to_numpy(
                dtype="datetime64[D]"
            ),
            original["datas"]
        )

        np.testing.assert_array_equal(
            dados[colunas].to_numpy(),
            original["pm25"]
        )

        np.testing.assert_allclose(
            dados[
                ["temperatura_media", "vento_medio"]
            ].to_numpy(),
            original["clima"],
            rtol=1e-12,
            atol=1e-12
        )
