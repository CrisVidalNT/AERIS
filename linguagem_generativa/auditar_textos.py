from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import unicodedata

RAIZ = Path(__file__).resolve().parents[1]

TRIAGEM = RAIZ / "data/linguagem/silver/triagem"
REVISAO = RAIZ / "data/linguagem/silver/revisao"
DOCS = RAIZ / "docs/linguagem"

REVISAO.mkdir(parents=True, exist_ok=True)

CATALOGO = DOCS / "fontes/catalogo_artigos.json"

catalogo = json.loads(
    CATALOGO.read_text(encoding="utf-8")
)

PADROES = {
    "resumo_ingles": re.compile(
        r"^\s*abstract\b", re.I
    ),
    "palavras_chave_ingles": re.compile(
        r"^\s*key\s*words?\b", re.I
    ),
    "referencias": re.compile(
        r"^\s*(?:\d+\.?\s*)?"
        r"(referências(?: bibliográficas)?|references)\s*$",
        re.I
    ),
    "administrativo": re.compile(
        r"correspondência|endereço eletrônico|"
        r"recebido em|aceito em|financiamento|"
        r"conflito de interesses|e-mail",
        re.I
    ),
    "unidade_para_revisar": re.compile(
        r"(?<![\wµμ])g\s*[.·/]\s*m\s*[-−]?\s*3"
    ),
    "caractere_corrompido": re.compile(
        r"\ufffd|\x00"
    )
}

PADRAO_SECAO = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s*)?"
    r"(resumo|abstract|introdução|"
    r"materiais? e métodos|metodologia|"
    r"métodos|resultados(?: e discussão)?|"
    r"discussão|conclusões?|considerações finais|"
    r"referências(?: bibliográficas)?|references)\s*$",
    re.I
)


def sha256(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()


def auditar_documento(fonte):

    identificador = fonte["id"]
    caminho = TRIAGEM / f"{identificador}.jsonl"

    if sha256(caminho) != fonte["sha256_extracao"]:
        raise RuntimeError(
            f"Extracao alterada: {identificador}"
        )

    registros = [
        json.loads(linha)
        for linha in caminho.read_text(
            encoding="utf-8"
        ).splitlines()
        if linha.strip()
    ]

    if len(registros) != fonte["paginas"]:
        raise RuntimeError(
            f"Quantidade de paginas divergente: {identificador}"
        )

    ocorrencias = Counter()
    secoes = []
    texto_revisao = []

    total_caracteres = 0
    total_palavras = 0

    for registro in registros:

        pagina = registro["pagina"]
        texto = registro["texto_bruto"]

        total_caracteres += len(texto)
        total_palavras += len(texto.split())

        linhas = unicodedata.normalize(
            "NFC", texto
        ).splitlines()

        texto_revisao.append(
            f"\n========== PAGINA {pagina} ==========\n"
        )

        for numero, linha in enumerate(linhas, start=1):

            marcadores = []

            for nome, padrao in PADROES.items():

                if padrao.search(linha):
                    ocorrencias[nome] += 1
                    marcadores.append(nome)

            if PADRAO_SECAO.match(linha):
                secoes.append({
                    "pagina": pagina,
                    "linha": numero,
                    "secao": linha.strip()
                })

            if (
                linha.rstrip().endswith("-")
                and numero < len(linhas)
                and linhas[numero].lstrip()[:1].islower()
            ):
                ocorrencias["possivel_fragmentacao"] += 1
                marcadores.append("possivel_fragmentacao")

            etiqueta = (
                " [" + ", ".join(marcadores) + "]"
                if marcadores else ""
            )

            texto_revisao.append(
                f"{numero:04d}{etiqueta} | {linha}"
            )

    destino = REVISAO / f"{identificador}_revisao.txt"

    destino.write_text(
        "\n".join(texto_revisao),
        encoding="utf-8"
    )

    resultado = {
        "id_documento": identificador,
        "sha256_extracao": sha256(caminho),
        "integridade_verificada": True,
        "paginas": len(registros),
        "caracteres_brutos": total_caracteres,
        "palavras_aproximadas": total_palavras,
        "ocorrencias": dict(ocorrencias),
        "secoes_detectadas": secoes,
        "arquivo_revisao": destino.relative_to(RAIZ).as_posix(),
        "aprovado_para_treino": False
    }

    print(f"\n========== {identificador} ==========")
    print("Integridade: OK")
    print("Paginas:", len(registros))
    print("Caracteres:", total_caracteres)
    print("Palavras aproximadas:", total_palavras)

    print("\nOcorrencias para revisao:")

    for nome, quantidade in ocorrencias.items():
        print(f"  {nome}: {quantidade}")

    print("\nSecoes detectadas:")

    for secao in secoes:
        print(
            f"  Pagina {secao['pagina']} | "
            f"Linha {secao['linha']} | "
            f"{secao['secao']}"
        )

    return resultado


def main():

    print("\n--- AUDITORIA SILVER AERIS ---")

    resultados = [
        auditar_documento(fonte)
        for fonte in catalogo["fontes"]
    ]

    relatorio = {
        "projeto": "AERIS",
        "etapa": "Auditoria Silver",
        "documentos": len(resultados),
        "total_caracteres": sum(
            r["caracteres_brutos"]
            for r in resultados
        ),
        "total_palavras_aproximadas": sum(
            r["palavras_aproximadas"]
            for r in resultados
        ),
        "documentos_aprovados": 0,
        "resultados": resultados
    }

    destino = DOCS / "relatorio_auditoria_textual.json"

    destino.write_text(
        json.dumps(
            relatorio,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n--- AUDITORIA FINALIZADA ---")
    print("Documentos:", relatorio["documentos"])
    print("Caracteres:", relatorio["total_caracteres"])
    print("Palavras:", relatorio["total_palavras_aproximadas"])
    print("Documentos aprovados:", 0)
    print("Relatorio:", destino)


if __name__ == "__main__":
    main()
