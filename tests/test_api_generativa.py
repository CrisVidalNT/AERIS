from fastapi.testclient import TestClient
from servidor_aeris import app

cliente = TestClient(app)


def test_health_generativa():

    resposta = cliente.get(
        "/health/generativa"
    )

    assert resposta.status_code == 200
    assert resposta.json()["conceitos"] == 48


def test_geracao_textual():

    resposta = cliente.post(
        "/api/gerar",
        json={
            "pergunta": "Onde se concentra a PM2,5?"
        }
    )

    assert resposta.status_code == 200

    dados = resposta.json()

    assert dados["abstencao"] is False
    assert dados["experimental"] is True

    assert dados["metodo"] == (
        "classificador_lexical_decoder_v05"
    )

    assert dados["resposta"] == (
        "O PM2,5 pode estar presente em ambientes "
        "internos e externos, especialmente onde "
        "existem fontes de emissão ou transporte "
        "de partículas."
    )


def test_abstencao():

    resposta = cliente.post(
        "/api/gerar",
        json={
            "pergunta": "Qual é a capital da França?"
        }
    )

    assert resposta.status_code == 200

    dados = resposta.json()

    assert dados["abstencao"] is True
    assert dados["metodo"] == "abstencao"


def test_pergunta_vazia():

    resposta = cliente.post(
        "/api/gerar",
        json={"pergunta": " "}
    )

    assert resposta.status_code == 422


def test_limite_pergunta():

    resposta = cliente.post(
        "/api/gerar",
        json={"pergunta": "a" * 501}
    )

    assert resposta.status_code == 422


def test_metricas_generativas():

    cliente.post(
        "/api/gerar",
        json={
            "pergunta": "Onde se concentra a PM2,5?"
        }
    )

    resposta = cliente.get("/metrics")

    assert resposta.status_code == 200

    assert "aeris_geracao_resultados_total" in (
        resposta.text
    )

    assert 'endpoint="/api/gerar"' in resposta.text

    assert 'resultado="gerada"' in resposta.text
