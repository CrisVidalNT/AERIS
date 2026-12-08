from pathlib import Path
import hashlib
import json
import re
import unicodedata

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "data/linguagem"

BRONZE = BASE / "bronze"
SILVER = BASE / "silver"
GOLD = BASE / "gold/versao_01"

GOLD.mkdir(parents=True, exist_ok=True)

def sha256(texto):
    return hashlib.sha256(
        texto.encode("utf-8")
    ).hexdigest()

def ler_linhas(caminho):
    return [
        linha.strip()
        for linha in caminho.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if linha.strip()
    ]

def salvar_jsonl(caminho, registros):
    caminho.parent.mkdir(
        parents=True, exist_ok=True
    )

    caminho.write_bytes(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in registros
        ).encode("utf-8")
    )

def registro(id_, texto, origem, conjunto, **meta):

    texto = unicodedata.normalize("NFC", texto).strip()

    assert texto
    assert "\ufffd" not in texto
    assert "\x00" not in texto

    return {
        "id": id_,
        "texto": texto,
        "origem": origem,
        "conjunto": conjunto,
        "sha256_texto": sha256(texto),
        **meta
    }

registros = []

# =====================================
# 1. CORPUS HISTORICO
# =====================================

historico = BRONZE / "historico"

original = ler_linhas(
    historico / "corpus_ambiental.txt"
)

adicional = ler_linhas(
    historico / "corpus_adicional.txt"
)

assert len(original) == 30
assert len(adicional) == 28

for i, texto in enumerate(original):

    registros.append(registro(
        f"HIST_ORIGINAL_{i+1:03}",
        texto,
        "corpus_ambiental.txt",
        "treino" if i < 24 else "validacao"
    ))

for i, texto in enumerate(adicional):

    registros.append(registro(
        f"HIST_ADICIONAL_{i+1:03}",
        texto,
        "corpus_adicional.txt",
        "treino"
    ))

# =====================================
# 2. RESUMOS CIENTIFICOS
# =====================================

catalogo = json.loads(
    (RAIZ / "docs/linguagem/fontes/catalogo_artigos.json")
    .read_text(encoding="utf-8-sig")
)

fontes = {
    f["id"]: f
    for f in catalogo["fontes"]
}

piloto = [
    json.loads(linha)
    for linha in ler_linhas(
        SILVER / "candidatos/lote_piloto.jsonl"
    )
]

assert len(piloto) == 2

for item in piloto:

    assert sha256(item["texto"]) == item["sha256_texto"]

    registros.append(registro(
        item["id"],
        item["texto"],
        "artigo_cientifico",
        "treino",
        documento=item["id_documento"],
        doi=item["doi"],
        titulo=item["titulo_fonte"],
        autores=fontes[item["id_documento"]].get("autores"),
        licenca="CC BY",
        transformacoes=item["transformacoes"],
        revisao="Resumo conferido na auditoria; uso experimental"
    ))

# Recuperacao do resumo do ART001
caminho = SILVER / "triagem/ART001.jsonl"

assert hashlib.sha256(
    caminho.read_bytes()
).hexdigest() == fontes["ART001"]["sha256_extracao"]

paginas = [
    json.loads(linha)
    for linha in ler_linhas(caminho)
]

pagina = next(
    p for p in paginas if p["pagina"] == 1
)

linhas = unicodedata.normalize(
    "NFC", pagina["texto_bruto"]
).splitlines()

resumo = " ".join(linhas[9:21])

assert resumo.startswith("Pretendeu-se identificar")
assert resumo.strip().endswith("elevadas na região.")

# Correcao confirmada na publicacao HTML
resumo, quantidade = re.subn(
    r"(?<!\w)g\.m-3",
    "µg/m³",
    resumo
)

assert quantidade == 2

resumo = re.sub(r"\s+", " ", resumo)

registros.append(registro(
    "ART001_RESUMO_PT",
    resumo,
    "artigo_cientifico",
    "treino",
    documento="ART001",
    doi="10.1590/0102-7786332006",
    titulo=fontes["ART001"]["titulo"],
    autores=fontes["ART001"].get("autores"),
    licenca="CC BY",
    transformacoes=[
        "Selecao do resumo em portugues",
        "Restauracao de duas unidades confirmadas na SciELO",
        "Normalizacao de espacos"
    ],
    fonte_verificacao=(
        "https://www.scielo.br/j/rbmet/a/"
        "vP83Tz7dhtghvHv3MNPg5tf/"
    )
))

# =====================================
# 3. CORPUS INSTRUCIONAL SINTETICO
# =====================================

perguntas = [
    ("O que é a AERIS?",
     "A AERIS é um sistema de inteligência artificial aplicado à qualidade do ar."),

    ("O que a AERIS simula?",
     "A AERIS gera cenários sintéticos de concentração de material particulado."),

    ("O que é PM2,5?",
     "PM2,5 representa partículas com diâmetro aerodinâmico de até 2,5 micrômetros."),

    ("O que é PM10?",
     "PM10 representa partículas com diâmetro aerodinâmico de até 10 micrômetros."),

    ("O que é material particulado?",
     "É uma mistura de partículas sólidas e líquidas suspensas na atmosfera."),

    ("Como o vento influencia a poluição?",
     "O vento pode transportar e dispersar os poluentes atmosféricos."),

    ("Como a chuva influencia a qualidade do ar?",
     "A chuva pode remover parte das partículas presentes na atmosfera."),

    ("Quais são as fontes de poluição atmosférica?",
     "Veículos, indústrias, queimadas e processos naturais podem emitir poluentes."),

    ("O que é dispersão atmosférica?",
     "É o transporte e a distribuição dos poluentes na atmosfera."),

    ("Qual é a unidade de concentração do PM2,5?",
     "A concentração pode ser expressa em microgramas por metro cúbico."),

    ("A temperatura determina a poluição?",
     "Não. A concentração depende de emissões e de diferentes condições ambientais."),

    ("Por que monitorar a qualidade do ar?",
     "O monitoramento permite acompanhar as concentrações e suas variações."),

    ("A poluição pode afetar a saúde?",
     "A exposição aos poluentes atmosféricos pode provocar efeitos adversos à saúde."),

    ("O que é um cenário sintético?",
     "É uma representação produzida por um modelo e não uma observação real."),

    ("A AERIS prevê o futuro?",
     "O modelo ambiental gera cenários condicionados, não previsões meteorológicas."),

    ("O que é um sensor ambiental?",
     "É um dispositivo utilizado para medir variáveis do ambiente."),

    ("O que é um pico de concentração?",
     "É um valor elevado de concentração em determinado intervalo de tempo."),

    ("O que é monóxido de carbono?",
     "É um gás que pode ser produzido pela combustão incompleta de materiais."),

    ("O que é um token?",
     "Neste modelo, um token representa um caractere do texto."),

    ("O que é um embedding?",
     "É uma representação vetorial aprendida pela rede neural."),

    ("Como o Transformer aprende?",
     "O modelo ajusta seus parâmetros para reduzir a perda das previsões."),

    ("O que é atenção causal?",
     "É um mecanismo que bloqueia o acesso às posições futuras da sequência."),

    ("Como o modelo gera texto?",
     "O modelo prevê um caractere e utiliza a sequência resultante para continuar a geração."),

    ("O que é a função de perda?",
     "É uma função que quantifica o erro das previsões do modelo.")
]

sinteticos = []

for i, (p, r) in enumerate(perguntas):

    sinteticos.append(registro(
        f"INST_{i+1:03}",
        f"Pergunta: {p}\nResposta: {r}",
        "texto_sintetico",
        "treino",
        tipo="pergunta_resposta",
        geracao="Assistida por IA"
    ))

salvar_jsonl(
    BRONZE / "perguntas_respostas/lote_01.jsonl",
    sinteticos
)

registros.extend(sinteticos)

# =====================================
# 4. NOVOS EXEMPLOS DE TESTE
# =====================================

teste = [
    "A radiação solar participa de reações fotoquímicas na atmosfera.",
    "A umidade relativa expressa a relação entre o vapor presente e a condição de saturação.",
    "O ozônio troposférico pode ser formado por reações químicas entre poluentes.",
    "A calibração de instrumentos contribui para a confiabilidade das medições.",
    "A topografia pode influenciar a circulação do ar em uma região."
]

for i, texto in enumerate(teste):

    registros.append(registro(
        f"TESTE_{i+1:03}",
        texto,
        "texto_sintetico_reservado",
        "teste"
    ))

# =====================================
# 5. DEDUPLICACAO
# =====================================

unicos = {}

for item in registros:

    h = item["sha256_texto"]

    if h in unicos:

        anterior = unicos[h]

        if anterior["conjunto"] != item["conjunto"]:
            raise RuntimeError(
                "Duplicata entre conjuntos: " + item["id"]
            )

        continue

    unicos[h] = item

registros = list(unicos.values())

salvar_jsonl(
    SILVER / "corpus_consolidado.jsonl",
    registros
)

# =====================================
# 6. CAMADA GOLD
# =====================================

manifesto = {
    "projeto": "AERIS",
    "versao": "01",
    "tokenizacao_planejada": "caracteres",
    "conjuntos": {},
    "limitacoes": [
        "Corpus piloto de pequeno volume",
        "Validacao historica reaproveitada",
        "Teste sintetico e exploratorio",
        "Sem avaliacao definitiva de generalizacao"
    ]
}

for conjunto in ["treino", "validacao", "teste"]:

    selecionados = [
        r for r in registros
        if r["conjunto"] == conjunto
    ]

    assert selecionados

    texto = "\n\n".join(
        r["texto"] for r in selecionados
    )

    (GOLD / f"{conjunto}.txt").write_bytes(
        texto.encode("utf-8")
    )

    salvar_jsonl(
        GOLD / f"{conjunto}.jsonl",
        selecionados
    )

    manifesto["conjuntos"][conjunto] = {
        "registros": len(selecionados),
        "caracteres": len(texto),
        "palavras": len(texto.split()),
        "sha256": sha256(texto)
    }

    print(f"\n--- {conjunto.upper()} ---")

    for chave, valor in manifesto["conjuntos"][conjunto].items():
        print(chave, ":", valor)

(GOLD / "manifesto.json").write_text(
    json.dumps(
        manifesto, ensure_ascii=False, indent=2
    ),
    encoding="utf-8"
)

print("\n--- CAMADA GOLD CONCLUIDA ---")
print("Total de registros:", len(registros))
print("Diretorio:", GOLD)
