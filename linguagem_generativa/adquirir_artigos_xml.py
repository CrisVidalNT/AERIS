from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import hashlib
import json
import re
import time

RAIZ = Path(__file__).resolve().parents[1]

BRONZE = RAIZ / "data/linguagem/bronze/europe_pmc"
DOCS = RAIZ / "docs/linguagem/fontes"

BRONZE.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"

LIMITE = 12
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

TEMAS = {
    "qualidade_do_ar": (
        '"air pollution" OR "poluicao do ar" '
        'OR "qualidade do ar"'
    ),
    "material_particulado": (
        '"particulate matter" OR "material particulado" '
        'OR PM2.5'
    ),
    "meteorologia": (
        '"air pollution" AND '
        '(meteorology OR meteorologia OR dispersion)'
    ),
    "saude_ambiental": (
        '"air pollution" AND '
        '(health OR saude OR respiratory)'
    )
}

DOIS_HISTORICOS = {
    "10.1590/0102-7786332006",
    "10.1590/s1518-8787.2017051006523",
    "10.1590/0102-77863540082"
}


def agora():
    return datetime.now(timezone.utc).isoformat()


def requisitar(url):

    request = Request(
        url,
        headers={
            "User-Agent": "AERIS-Research-Corpus/1.0"
        }
    )

    try:
        with urlopen(request, timeout=60) as resposta:
            return resposta.read()
    finally:
        time.sleep(1)


def pesquisar(tema, termos):

    consulta = (
        f"({termos}) AND OPEN_ACCESS:y "
        "AND IN_PMC:y AND LANG:por"
    )

    parametros = urlencode({
        "query": consulta,
        "format": "json",
        "resultType": "core",
        "pageSize": 100
    })

    url = f"{API}/search?{parametros}"

    bruto = requisitar(url)

    caminho = BRONZE / f"busca_{tema}.json"
    caminho.write_bytes(bruto)

    dados = json.loads(bruto)

    resultados = dados.get(
        "resultList", {}
    ).get("result", [])

    print(f"\nTema: {tema}")
    print("Resultados encontrados:", dados.get("hitCount", 0))
    print("Resultados retornados:", len(resultados))

    return resultados


def analisar_xml(bruto):

    raiz = ET.fromstring(bruto)

    artigo = (
        raiz if raiz.tag == "article"
        else raiz.find("article")
    )

    if artigo is None:
        return None, "XML sem artigo reconhecido"

    idioma = artigo.attrib.get(XML_LANG, "").lower()

    if idioma.split("-")[0] != "pt":
        return None, f"Idioma nao confirmado: {idioma}"

    tipo = artigo.attrib.get("article-type", "")

    if tipo not in {"research-article", "review-article"}:
        return None, f"Tipo nao elegivel: {tipo}"

    meta = artigo.find("./front/article-meta")

    if meta is None:
        return None, "Metadados ausentes"

    licencas = []

    for elemento in meta.findall("./permissions/license"):

        for item in elemento.iter():

            for atributo, valor in item.attrib.items():

                if atributo.split("}")[-1] == "href":
                    licencas.append(valor)

    validas = [
        url for url in licencas
        if re.fullmatch(
            r"https?://(?:www\.)?creativecommons\.org/"
            r"licenses/by/[0-9.]+(?:/[a-z-]+)?/?",
            url,
            flags=re.I
        )
    ]

    if not validas:
        return None, "Licenca CC BY explicita nao localizada"

    corpo = artigo.find("body")

    if corpo is None:
        return None, "Corpo textual ausente"

    caracteres = len(
        " ".join(corpo.itertext()).strip()
    )

    if caracteres < 1000:
        return None, "Corpo textual insuficiente"

    return {
        "idioma": idioma,
        "tipo_artigo": tipo,
        "licencas_encontradas": licencas,
        "licencas_cc_by": validas,
        "caracteres_brutos_corpo": caracteres
    }, None


def main():

    print("\n--- AQUISICAO AUTOMATIZADA AERIS ---")

    candidatos = {}
    falhas = []
    rejeitados = []
    adquiridos = []

    for tema, termos in TEMAS.items():

        try:
            resultados = pesquisar(tema, termos)

        except Exception as erro:
            falhas.append({
                "tema": tema,
                "erro": str(erro)
            })
            print("Falha na busca:", erro)
            continue

        for registro in resultados:

            pmcid = registro.get("pmcid")

            if not pmcid or not re.fullmatch(
                r"PMC\d+", pmcid
            ):
                continue

            doi = str(
                registro.get("doi") or ""
            ).strip().lower()

            if doi in DOIS_HISTORICOS:
                continue

            if pmcid not in candidatos:
                candidatos[pmcid] = {
                    "registro": registro,
                    "temas": []
                }

            candidatos[pmcid]["temas"].append(tema)

    print("\nCandidatos unicos:", len(candidatos))

    dois_utilizados = set(DOIS_HISTORICOS)

    for pmcid, candidato in candidatos.items():

        if len(adquiridos) >= LIMITE:
            break

        registro = candidato["registro"]

        doi = str(
            registro.get("doi") or ""
        ).strip().lower()

        if doi and doi in dois_utilizados:
            continue

        url = f"{API}/{pmcid}/fullTextXML"

        caminho = BRONZE / f"{pmcid}.xml"

        try:

            if caminho.exists():
                bruto = caminho.read_bytes()
            else:
                bruto = requisitar(url)

            analise, motivo = analisar_xml(bruto)

            if motivo:

                rejeitados.append({
                    "pmcid": pmcid,
                    "motivo": motivo
                })

                print(f"REJEITADO {pmcid}: {motivo}")
                continue

            if not caminho.exists():
                caminho.write_bytes(bruto)

            sha256 = hashlib.sha256(bruto).hexdigest()

            metadados = {
                "id": pmcid,
                "doi": doi,
                "titulo": registro.get("title"),
                "autores": registro.get("authorString"),
                "ano": registro.get("pubYear"),
                "temas": candidato["temas"],
                "url_origem": url,
                "arquivo": caminho.relative_to(
                    RAIZ
                ).as_posix(),
                "sha256": sha256,
                "tamanho_bytes": len(bruto),
                "data_registro": agora(),
                **analise,
                "status": "pendente_validacao",
                "aprovado_para_treino": False
            }

            adquiridos.append(metadados)

            if doi:
                dois_utilizados.add(doi)

            print(f"\nADQUIRIDO: {pmcid}")
            print("Titulo:", metadados["titulo"])
            print("DOI:", doi)
            print("Licenca:", analise["licencas_cc_by"])
            print(
                "Caracteres brutos:",
                analise["caracteres_brutos_corpo"]
            )

        except Exception as erro:

            falhas.append({
                "pmcid": pmcid,
                "erro": str(erro)
            })

            print(f"FALHA {pmcid}: {erro}")

    relatorio = {
        "projeto": "AERIS",
        "fonte": "Europe PMC",
        "camada": "Bronze",
        "data_execucao": agora(),
        "temas_pesquisados": TEMAS,
        "limite_artigos": LIMITE,
        "total_candidatos": len(candidatos),
        "total_adquiridos": len(adquiridos),
        "total_rejeitados": len(rejeitados),
        "total_falhas": len(falhas),
        "caracteres_brutos": sum(
            artigo["caracteres_brutos_corpo"]
            for artigo in adquiridos
        ),
        "artigos": adquiridos,
        "rejeitados": rejeitados,
        "falhas": falhas
    }

    destino = DOCS / "catalogo_europe_pmc.json"

    destino.write_text(
        json.dumps(
            relatorio,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n--- AQUISICAO FINALIZADA ---")
    print("Candidatos:", len(candidatos))
    print("Artigos adquiridos:", len(adquiridos))
    print("Rejeitados:", len(rejeitados))
    print("Falhas:", len(falhas))
    print("Caracteres brutos:", relatorio["caracteres_brutos"])
    print("Aprovados para treino: 0")
    print("Catalogo:", destino)


if __name__ == "__main__":
    main()
