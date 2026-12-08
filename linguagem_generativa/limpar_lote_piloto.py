from pathlib import Path
import hashlib
import json
import re
import unicodedata
import sys

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]

TRIAGEM = RAIZ / "data/linguagem/silver/triagem"
CANDIDATOS = RAIZ / "data/linguagem/silver/candidatos"
DOCS = RAIZ / "docs/linguagem"

CANDIDATOS.mkdir(parents=True, exist_ok=True)

catalogo = json.loads(
    (DOCS / "fontes/catalogo_artigos.json")
    .read_text(encoding="utf-8")
)

fontes = {
    fonte["id"]: fonte
    for fonte in catalogo["fontes"]
}

# Limites identificados durante a auditoria.
REGRAS = [
    {
        "id": "ART002",
        "pagina": 1,
        "inicio": 16,
        "fim": 31,
        "inicio_esperado": "OBJETIVO:",
        "fim_esperado": "concentração de material particulado fino na atmosfera.",
        "tema": "Material particulado e saúde"
    },
    {
        "id": "ART003",
        "pagina": 1,
        "inicio": 15,
        "fim": 26,
        "inicio_esperado": "O monitoramento contínuo",
        "fim_esperado": "foi devido ao transporte",
        "tema": "Emissões e dispersão atmosférica"
    }
]


def sha256(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()


def hash_texto(texto):
    return hashlib.sha256(
        texto.encode("utf-8")
    ).hexdigest()


def processar(regra):

    identificador = regra["id"]
    fonte = fontes[identificador]

    caminho = TRIAGEM / f"{identificador}.jsonl"

    if sha256(caminho) != fonte["sha256_extracao"]:
        raise RuntimeError(
            f"Falha de integridade: {identificador}"
        )

    registros = [
        json.loads(linha)
        for linha in caminho.read_text(
            encoding="utf-8"
        ).splitlines()
        if linha.strip()
    ]

    pagina = next(
        r for r in registros
        if r["pagina"] == regra["pagina"]
    )

    linhas = unicodedata.normalize(
        "NFC", pagina["texto_bruto"]
    ).splitlines()

    selecionadas = linhas[
        regra["inicio"] - 1:regra["fim"]
    ]

    if not selecionadas:
        raise RuntimeError("Trecho vazio.")

    if not selecionadas[0].strip().startswith(
        regra["inicio_esperado"]
    ):
        raise RuntimeError(
            f"Inicio inesperado: {identificador}"
        )

    if regra["fim_esperado"] not in selecionadas[-1]:
        raise RuntimeError(
            f"Fim inesperado: {identificador}"
        )

    bruto = "\n".join(selecionadas)

    texto = bruto
    transformacoes = [
        "Normalizacao Unicode NFC",
        "Selecao do resumo em portugues",
        "Exclusao de elementos administrativos e bibliograficos"
    ]

    if identificador == "ART003":

        texto, n1 = re.subn(
            r"numéri-\s+ca",
            "numérica",
            texto
        )

        texto, n2 = re.subn(
            r"PREP-CHEM-\s+SRC",
            "PREP-CHEM-SRC",
            texto
        )

        if n1:
            transformacoes.append(
                "Reconstrucao da palavra numerica"
            )

        if n2:
            transformacoes.append(
                "Preservacao da sigla PREP-CHEM-SRC"
            )

    texto = re.sub(r"\s+", " ", texto).strip()

    transformacoes.append(
        "Normalizacao de espacos e quebras de linha"
    )

    if "\ufffd" in texto or "\x00" in texto:
        raise RuntimeError(
            f"Caractere corrompido: {identificador}"
        )

    return {
        "id": f"{identificador}_RESUMO_PT",
        "id_documento": identificador,
        "titulo_fonte": fonte["titulo"],
        "doi": fonte["doi"],
        "licenca_catalogada": fonte["licenca"],
        "idioma": "pt-BR",
        "tema": regra["tema"],
        "tipo": "resumo_cientifico",
        "pagina_origem": regra["pagina"],
        "linha_inicio": regra["inicio"],
        "linha_fim": regra["fim"],
        "texto": texto,
        "caracteres": len(texto),
        "palavras": len(texto.split()),
        "sha256_texto": hash_texto(texto),
        "sha256_extracao": sha256(caminho),
        "transformacoes": transformacoes,
        "status": "pendente_validacao_cientifica",
        "aprovado_para_treino": False
    }


def main():

    resultados = [
        processar(regra)
        for regra in REGRAS
    ]

    hashes = [
        r["sha256_texto"]
        for r in resultados
    ]

    if len(hashes) != len(set(hashes)):
        raise RuntimeError("Textos duplicados.")

    destino = CANDIDATOS / "lote_piloto.jsonl"

    with destino.open("w", encoding="utf-8") as arquivo:

        for registro in resultados:

            arquivo.write(
                json.dumps(
                    registro,
                    ensure_ascii=False
                ) + "\n"
            )

            print(f"\n========== {registro['id']} ==========")
            print("Caracteres:", registro["caracteres"])
            print("Palavras:", registro["palavras"])
            print("Transformacoes:", registro["transformacoes"])
            print("\nTexto limpo:")
            print(registro["texto"])

    relatorio = {
        "projeto": "AERIS",
        "etapa": "Limpeza Silver - lote piloto",
        "documentos_processados": len(resultados),
        "documentos_aprovados": 0,
        "total_caracteres": sum(
            r["caracteres"] for r in resultados
        ),
        "total_palavras": sum(
            r["palavras"] for r in resultados
        ),
        "sha256_lote": sha256(destino),
        "documentos_retidos": [
            {
                "id": "ART001",
                "motivo": (
                    "Texto em ingles nos trechos "
                    "inspecionados e unidades pendentes "
                    "de verificacao"
                )
            }
        ],
        "saida": destino.relative_to(RAIZ).as_posix()
    }

    (DOCS / "relatorio_limpeza_piloto.json").write_text(
        json.dumps(
            relatorio,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n--- LIMPEZA SILVER FINALIZADA ---")
    print("Registros:", len(resultados))
    print("Caracteres:", relatorio["total_caracteres"])
    print("Palavras:", relatorio["total_palavras"])
    print("Duplicatas exatas: 0")
    print("Aprovados para treino: 0")
    print("Arquivo:", destino)


if __name__ == "__main__":
    main()
