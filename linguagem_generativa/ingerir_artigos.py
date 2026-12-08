from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pymupdf

RAIZ = Path(__file__).resolve().parents[1]

BRONZE = RAIZ / "data/linguagem/bronze/artigos"
SILVER = RAIZ / "data/linguagem/silver/triagem"
DOCS = RAIZ / "docs/linguagem/fontes"

SILVER.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

FONTES = [
    {
        "id": "ART001",
        "titulo": (
            "Condições Atmosféricas que Favorecem "
            "a Concentração de Poluentes no Sul do Brasil"
        ),
        "autores": [
            "Miriam de Oliveira Baumbach",
            "Nisia Brusche"
        ],
        "ano": 2018,
        "periodico": "Revista Brasileira de Meteorologia",
        "doi": "10.1590/0102-7786332006",
        "licenca": "CC BY",
        "url": (
            "https://www.scielo.br/j/rbmet/a/"
            "vP83Tz7dhtghvHv3MNPg5tf/"
        ),
        "tema": "Meteorologia e dispersão",
        "sha256_esperado": (
            "3d9619a517f2c3c58407d7ac59de0f8f6"
            "f209222f0cfe20484ed72325f77c7e0"
        )
    },
    {
        "id": "ART002",
        "titulo": (
            "Associação entre concentração de partículas "
            "finas na atmosfera e doenças respiratórias "
            "agudas em crianças"
        ),
        "autores": [
            "Antônio Paula Nascimento",
            "Jane Meri Santos",
            "José Geraldo Mill",
            "Juliana Bottoni de Souza",
            "Neyval Costa Reis Júnior",
            "Valdério Anselmo Reisen"
        ],
        "ano": 2017,
        "periodico": "Revista de Saúde Pública",
        "doi": "10.1590/S1518-8787.2017051006523",
        "licenca": "CC BY",
        "url": (
            "https://www.scielo.br/j/rsp/a/"
            "DM6F6tP3Scv3twmZzcYfxdj/"
        ),
        "tema": "Material particulado e saúde",
        "sha256_esperado": (
            "1eb1e087eae5cf019a57d140f98a2560d"
            "7bc3f02950b24330034411be22dde7b"
        )
    },
    {
        "id": "ART003",
        "titulo": (
            "Estudo da Dispersão do Monóxido de Carbono "
            "Associado a Emissão Veicular na Região "
            "Metropolitana de Porto Alegre com o Sistema "
            "de Modelagem Numérica CCATT - BRAMS"
        ),
        "autores": [
            "Karen Leandra Ávila da Silva",
            "Marcelo Félix Alonso",
            "Sabrina Feltes de Moura",
            "Túlio Felipe Verdi Filho"
        ],
        "ano": 2021,
        "periodico": "Revista Brasileira de Meteorologia",
        "doi": "10.1590/0102-77863540082",
        "licenca": "CC BY",
        "url": (
            "https://www.scielo.br/j/rbmet/a/"
            "6vpVXYVM7C348bsnHw3sKXq/"
        ),
        "tema": "Emissões e modelagem atmosférica",
        "sha256_esperado": (
            "23e6f4e22945403f99a99c814d94a9ed6"
            "a038da779dc55f80154b0aa8d0922f5"
        )
    }
]


def calcular_hash(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()


def salvar_json(caminho, dados):
    caminho.write_text(
        json.dumps(
            dados,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def main():

    catalogo = []
    total_paginas = 0
    total_caracteres = 0

    # Verificar a integridade antes da extração.
    for fonte in FONTES:

        pdf = BRONZE / f"{fonte['id']}.pdf"

        if not pdf.is_file():
            raise FileNotFoundError(pdf)

        if calcular_hash(pdf) != fonte["sha256_esperado"]:
            raise RuntimeError(
                f"Falha de integridade: {pdf.name}"
            )

    print("\n--- CATALOGACAO E EXTRACAO AERIS ---")

    for fonte in FONTES:

        pdf = BRONZE / f"{fonte['id']}.pdf"
        registros = []

        with pymupdf.open(pdf) as doc:

            for numero, pagina in enumerate(doc, start=1):

                texto = pagina.get_text()

                registros.append({
                    "id_documento": fonte["id"],
                    "pagina": numero,
                    "doi": fonte["doi"],
                    "texto_bruto": texto,
                    "quantidade_caracteres": len(texto),
                    "status": "pendente_de_revisao",
                    "aprovado_para_treino": False
                })

        caracteres = sum(
            r["quantidade_caracteres"]
            for r in registros
        )

        destino = SILVER / f"{fonte['id']}.jsonl"

        with destino.open("w", encoding="utf-8") as arquivo:
            for registro in registros:
                arquivo.write(
                    json.dumps(
                        registro,
                        ensure_ascii=False
                    ) + "\n"
                )

        metadados = {
            **fonte,
            "origem": pdf.relative_to(RAIZ).as_posix(),
            "destino_extracao": (
                destino.relative_to(RAIZ).as_posix()
            ),
            "tamanho_bytes": pdf.stat().st_size,
            "sha256_pdf": calcular_hash(pdf),
            "sha256_extracao": calcular_hash(destino),
            "paginas": len(registros),
            "caracteres_extraidos": caracteres,
            "paginas_sem_texto": sum(
                not r["texto_bruto"].strip()
                for r in registros
            ),
            "integridade_verificada": True,
            "status_qualidade": "pendente_de_revisao",
            "aprovado_para_treino": False
        }

        catalogo.append(metadados)

        total_paginas += len(registros)
        total_caracteres += caracteres

        print(f"\nDocumento: {fonte['id']}")
        print("DOI:", fonte["doi"])
        print("Licenca:", fonte["licenca"])
        print("Paginas:", len(registros))
        print("Caracteres:", caracteres)
        print("Integridade: OK")
        print("Extracao:", destino.name)

    resultado = {
        "projeto": "AERIS",
        "versao_catalogo": "1.0",
        "data_processamento": datetime.now(
            timezone.utc
        ).isoformat(),
        "biblioteca_extracao": "PyMuPDF",
        "versao_biblioteca": pymupdf.VersionBind,
        "total_documentos": len(catalogo),
        "total_paginas": total_paginas,
        "total_caracteres": total_caracteres,
        "fontes": catalogo
    }

    salvar_json(
        DOCS / "catalogo_artigos.json",
        resultado
    )

    print("\n--- PROCESSAMENTO FINALIZADO ---")
    print("Documentos:", len(catalogo))
    print("Paginas:", total_paginas)
    print("Caracteres:", total_caracteres)
    print("Catalogo gerado: SIM")
    print("Dados aguardando revisao: SIM")


if __name__ == "__main__":
    main()
