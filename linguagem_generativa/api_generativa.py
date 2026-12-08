import logging

from functools import lru_cache
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter

from .inferencia_v05 import AerisV05

router = APIRouter(tags=["Geracao textual"])

logger = logging.getLogger(__name__)

bloqueio = Lock()

RESULTADOS = Counter(
    "aeris_geracao_resultados_total",
    "Resultados da geracao textual da AERIS",
    ["resultado"]
)


class PerguntaGenerativa(BaseModel):

    pergunta: str = Field(
        min_length=1,
        max_length=500
    )


@lru_cache(maxsize=1)
def carregar_aeris():

    return AerisV05(
        usar_politica=True
    )


@router.get("/health/generativa")
def health_generativa():

    try:

        with bloqueio:

            aeris = carregar_aeris()

        return {
            "status": "ok",
            "versao": "v05",
            "conceitos": len(aeris.conceitos),
            "politica_abstencao": True,
            "experimental": True
        }

    except Exception:

        logger.exception(
            "Falha ao carregar modelos generativos"
        )

        raise HTTPException(
            status_code=503,
            detail="Modelo generativo indisponivel"
        )


@router.post("/api/gerar")
def gerar_texto(dados: PerguntaGenerativa):

    pergunta = dados.pergunta.strip()

    if not pergunta:

        RESULTADOS.labels(
            resultado="entrada_invalida"
        ).inc()

        raise HTTPException(
            status_code=422,
            detail="Digite uma pergunta."
        )

    try:

        with bloqueio:

            aeris = carregar_aeris()

            resultado = aeris.gerar(pergunta)

        abstencao = resultado["abstencao"]

        RESULTADOS.labels(
            resultado=(
                "abstencao"
                if abstencao
                else "gerada"
            )
        ).inc()

        return {
            "resposta": resultado["resposta"],
            "abstencao": abstencao,
            "metodo": resultado["metodo"],
            "motivo": resultado.get("motivo"),
            "experimental": True
        }

    except Exception:

        RESULTADOS.labels(
            resultado="erro"
        ).inc()

        logger.exception(
            "Falha na geracao textual"
        )

        raise HTTPException(
            status_code=503,
            detail="Modelo generativo indisponivel"
        )
