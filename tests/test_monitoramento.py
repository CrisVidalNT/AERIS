from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from servidor_aeris import app

client = TestClient(app)


def obter_metrica(nome, rotulos):

    resposta = client.get("/metrics")

    assert resposta.status_code == 200

    for familia in text_string_to_metric_families(
        resposta.text
    ):
        for amostra in familia.samples:

            if (
                amostra.name == nome
                and amostra.labels == rotulos
            ):
                return amostra.value

    return 0.0


def test_endpoint_metrics():

    resposta = client.get("/metrics")

    assert resposta.status_code == 200

    assert "aeris_http_requests" in resposta.text
    assert "aeris_http_request_duration_seconds" in resposta.text
    assert "aeris_chat_responses" in resposta.text


def test_contador_requisicoes():

    nome = "aeris_http_requests_total"

    rotulos = {
        "endpoint": "/health",
        "metodo": "GET",
        "status": "200"
    }

    antes = obter_metrica(nome, rotulos)

    resposta = client.get("/health")

    assert resposta.status_code == 200

    depois = obter_metrica(nome, rotulos)

    assert depois == antes + 1


def test_monitoramento_entrada_invalida():

    nome = "aeris_http_requests_total"

    rotulos = {
        "endpoint": "/api/chat",
        "metodo": "POST",
        "status": "422"
    }

    antes = obter_metrica(nome, rotulos)

    resposta = client.post(
        "/api/chat",
        json={"pergunta": ""}
    )

    assert resposta.status_code == 422

    depois = obter_metrica(nome, rotulos)

    assert depois == antes + 1


def test_monitoramento_transformer():

    nome = "aeris_chat_responses_total"

    rotulos = {"mecanismo": "Transformer"}

    antes = obter_metrica(nome, rotulos)

    resposta = client.post(
        "/api/chat",
        json={"pergunta": "Explique o PM2,5"}
    )

    assert resposta.status_code == 200
    assert resposta.json()["metodo"] == "Transformer"

    depois = obter_metrica(nome, rotulos)

    assert depois == antes + 1


def test_histograma_latencia():

    nome = "aeris_http_request_duration_seconds_count"

    rotulos = {"endpoint": "/api/chat"}

    antes = obter_metrica(nome, rotulos)

    resposta = client.post(
        "/api/chat",
        json={"pergunta": "Oi"}
    )

    assert resposta.status_code == 200

    depois = obter_metrica(nome, rotulos)

    assert depois == antes + 1
