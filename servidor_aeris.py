
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PASTA = Path(__file__).resolve().parent

# Localizar nosso chat
PASTA_CHAT = PASTA / "mini_transformer" / "chat"
sys.path.insert(0, str(PASTA_CHAT))

from responder_chat import responder

# Criar a API

from time import perf_counter
from fastapi import Request, Response
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)

app = FastAPI(title="AERIS 2.0")

REQUISICOES = Counter(
    "aeris_http_requests_total",
    "Total de requisicoes HTTP",
    ["metodo", "endpoint", "status"]
)

LATENCIA = Histogram(
    "aeris_http_request_duration_seconds",
    "Duracao das requisicoes em segundos",
    ["endpoint"],
    buckets=(
        0.005, 0.01, 0.025, 0.05,
        0.1, 0.25, 0.5, 1.0,
        2.5, 5.0, 10.0
    )
)

RESPOSTAS_CHAT = Counter(
    "aeris_chat_responses_total",
    "Respostas do chat por mecanismo",
    ["mecanismo"]
)


@app.middleware("http")
async def monitorar_requisicoes(
    request: Request, call_next
):

    endpoint = request.url.path

    if endpoint not in ["/api/chat", "/api/gerar", "/health", "/health/generativa"]:
        return await call_next(request)

    inicio = perf_counter()
    status = 500

    try:

        resposta = await call_next(request)
        status = resposta.status_code

        return resposta

    finally:

        duracao = perf_counter() - inicio

        REQUISICOES.labels(
            metodo=request.method,
            endpoint=endpoint,
            status=str(status)
        ).inc()

        LATENCIA.labels(
            endpoint=endpoint
        ).observe(duracao)


@app.get("/metrics", include_in_schema=False)
def metricas():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )




class PerguntaChat(BaseModel):
    pergunta: str = Field(min_length=1, max_length=300)


@app.post("/api/chat")
def conversar(dados: PerguntaChat):

    resposta, metodo = responder(dados.pergunta)

    RESPOSTAS_CHAT.labels(
        mecanismo=metodo
    ).inc()

    return {
        "resposta": resposta,
        "metodo": metodo
    }



@app.get("/health", tags=["Monitoramento"])
def health_check():

    arquivos = {
        "interface": PASTA / "frontend" / "index.html",
        "modelo_cvae": PASTA / "frontend" / "modelo.json"
    }

    verificacoes = {
        nome: caminho.is_file()
        for nome, caminho in arquivos.items()
    }

    if not all(verificacoes.values()):
        raise HTTPException(
            status_code=503,
            detail={
                "status": "indisponivel",
                "componentes": verificacoes
            }
        )

    return {
        "status": "ok",
        "aplicacao": "AERIS 2.0",
        "chat": "carregado",
        "componentes": verificacoes
    }


# AERIS: geracao textual v05
from linguagem_generativa.api_generativa import router as router_generativo

app.include_router(router_generativo)


# Disponibilizar a interface original
app.mount(
    "/",
    StaticFiles(
        directory=str(PASTA / "frontend"),
        html=True
    ),
    name="frontend"
)
