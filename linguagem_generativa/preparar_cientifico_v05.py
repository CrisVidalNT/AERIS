from pathlib import Path
from collections import Counter
import json
import hashlib
import unicodedata
import re

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "data/linguagem"

ORIGEM = BASE / "gold/versao_03_conceitual"
BRONZE = BASE / "bronze/cientifico_lote_01"
SILVER = BASE / "silver/cientifico_lote_01"
GOLD = BASE / "gold/versao_05_lote01"

# =====================================
# 1. CATALOGO DAS FONTES
# =====================================

fontes = {
    "EPA01": {
        "instituicao": "US EPA",
        "titulo": "Particulate Matter (PM) Basics",
        "url": "https://www.epa.gov/pm-pollution/particulate-matter-pm-basics"
    },
    "EPA02": {
        "instituicao": "US EPA",
        "titulo": "Sources of Indoor Particulate Matter",
        "url": "https://www.epa.gov/indoor-air-quality-iaq/sources-indoor-particulate-matter-pm"
    },
    "EPA03": {
        "instituicao": "US EPA",
        "titulo": "Health and Environmental Effects of Particulate Matter",
        "url": "https://www.epa.gov/pm-pollution/health-and-environmental-effects-particulate-matter-pm"
    },
    "EPA04": {
        "instituicao": "US EPA",
        "titulo": "Ground-level Ozone Basics",
        "url": "https://www.epa.gov/ground-level-ozone-pollution/ground-level-ozone-basics"
    },
    "EPA05": {
        "instituicao": "US EPA",
        "titulo": "Frequent Questions About Air Sensors",
        "url": "https://www.epa.gov/air-sensor-toolbox/frequent-questions-about-air-sensors"
    },
    "EPA06": {
        "instituicao": "US EPA",
        "titulo": "Course Outline and Key Points for Particle Pollution",
        "url": "https://www.epa.gov/pmcourse/course-outline-and-key-points-particle-pollution"
    }
}

# =====================================
# 2. NOVOS CONHECIMENTOS
# =====================================

lote = [
    {
        "numero": 25,
        "tema": "Ocorrencia de PM2,5",
        "fontes": ["EPA01", "EPA02", "EPA06"],
        "resposta": (
            "O PM2,5 pode estar presente em ambientes internos "
            "e externos, especialmente onde existem fontes de "
            "emissão ou transporte de partículas."
        ),
        "perguntas": [
            "Onde se concentra a PM2,5?",
            "Onde podemos encontrar PM2,5?",
            "Em quais ambientes existe material particulado fino?",
            "PM2,5 pode estar presente dentro de casa?",
            "As partículas finas existem apenas ao ar livre?",
            "Em que locais encontramos partículas PM2,5?",
            "Onde ocorre a presença de PM2,5 no ambiente?",
            "O PM2,5 está presente em ambientes fechados?",
            "É possível encontrar partículas finas tanto dentro quanto fora de edifícios?"
        ]
    },
    {
        "numero": 26,
        "tema": "Particulas primarias",
        "fontes": ["EPA01", "EPA06"],
        "resposta": (
            "Partículas primárias são emitidas diretamente "
            "por uma fonte de emissão."
        ),
        "perguntas": [
            "O que são partículas primárias?",
            "Defina material particulado primário.",
            "Como surgem os aerossóis primários?",
            "O que caracteriza a emissão primária de partículas?",
            "Explique a origem das partículas primárias.",
            "Uma partícula emitida diretamente é primária?",
            "O que significa material particulado primário?",
            "Como se formam as partículas de origem primária?",
            "Como classificamos partículas lançadas diretamente no ar pela fonte?"
        ]
    },
    {
        "numero": 27,
        "tema": "Particulas secundarias",
        "fontes": ["EPA01", "EPA06"],
        "resposta": (
            "Partículas secundárias são formadas na atmosfera "
            "por processos físico-químicos envolvendo "
            "substâncias precursoras."
        ),
        "perguntas": [
            "O que são partículas secundárias?",
            "Defina material particulado secundário.",
            "Como surgem os aerossóis secundários?",
            "Explique a formação secundária de partículas.",
            "O que caracteriza partículas de origem secundária?",
            "Como reações atmosféricas produzem partículas secundárias?",
            "Qual é a origem do material particulado secundário?",
            "Partículas secundárias são formadas no ar?",
            "Como classificamos partículas produzidas por transformações químicas na atmosfera?"
        ]
    },
    {
        "numero": 28,
        "tema": "Relacao PM2,5 e PM10",
        "fontes": ["EPA01"],
        "resposta": (
            "O PM2,5 corresponde à fração fina do PM10, "
            "com diâmetro aerodinâmico de até 2,5 micrômetros."
        ),
        "perguntas": [
            "Qual é a relação entre PM2,5 e PM10?",
            "PM2,5 faz parte do PM10?",
            "Qual a diferença entre PM10 e PM2,5?",
            "As partículas PM2,5 estão incluídas no PM10?",
            "Como comparar PM2,5 com PM10?",
            "PM10 inclui partículas finas?",
            "Qual fração do PM10 corresponde ao PM2,5?",
            "PM2,5 representa a parte fina do PM10?",
            "As duas categorias de material particulado possuem tamanhos sobrepostos?"
        ]
    },
    {
        "numero": 29,
        "tema": "Penetracao respiratoria",
        "fontes": ["EPA01", "EPA03"],
        "resposta": (
            "Devido ao tamanho reduzido, partículas finas "
            "podem penetrar profundamente nos pulmões."
        ),
        "perguntas": [
            "Até onde o PM2,5 pode penetrar no organismo?",
            "PM2,5 consegue atingir regiões profundas dos pulmões?",
            "Como partículas finas penetram no sistema respiratório?",
            "Por que o tamanho do PM2,5 facilita sua penetração pulmonar?",
            "As partículas finas alcançam o interior dos pulmões?",
            "Qual a relação entre tamanho de partícula e penetração pulmonar?",
            "O PM2,5 consegue penetrar profundamente nas vias respiratórias?",
            "Partículas pequenas podem alcançar regiões pulmonares profundas?",
            "O tamanho reduzido das partículas favorece sua entrada em regiões profundas do pulmão?"
        ]
    },
    {
        "numero": 30,
        "tema": "Efeitos cardiovasculares",
        "fontes": ["EPA03", "EPA06"],
        "resposta": (
            "A exposição ao material particulado fino está "
            "associada ao aumento do risco de problemas cardiovasculares."
        ),
        "perguntas": [
            "PM2,5 pode afetar o coração?",
            "Quais os riscos cardiovasculares do material particulado fino?",
            "Existe relação entre PM2,5 e doenças cardiovasculares?",
            "A exposição a partículas finas prejudica o sistema cardiovascular?",
            "Material particulado pode aumentar riscos cardíacos?",
            "Qual o efeito cardiovascular da exposição ao PM2,5?",
            "A poluição por partículas finas pode afetar o sistema circulatório?",
            "Partículas finas estão associadas a problemas do coração?",
            "A exposição à fração fina do material particulado está relacionada a maior risco cardiovascular?"
        ]
    },
    {
        "numero": 31,
        "tema": "Fontes internas",
        "fontes": ["EPA02", "EPA06"],
        "resposta": (
            "Cozinhar, fumar e queimar combustíveis são "
            "exemplos de fontes de partículas em ambientes internos."
        ),
        "perguntas": [
            "Quais são as fontes de partículas dentro de casa?",
            "Cozinhar pode produzir material particulado?",
            "Quais atividades domésticas geram partículas?",
            "Fumar em ambientes internos libera partículas?",
            "Cite fontes internas de material particulado.",
            "A combustão dentro de casa produz partículas?",
            "De onde vêm as partículas geradas em residências?",
            "Quais atividades liberam material particulado em locais fechados?",
            "Que atividades realizadas dentro de uma residência podem emitir partículas suspensas?"
        ]
    },
    {
        "numero": 32,
        "tema": "Visibilidade atmosferica",
        "fontes": ["EPA01", "EPA03"],
        "resposta": (
            "Partículas finas podem reduzir a visibilidade "
            "atmosférica ao interagir com a luz."
        ),
        "perguntas": [
            "Como o material particulado afeta a visibilidade?",
            "PM2,5 pode reduzir a visibilidade do ar?",
            "Por que partículas finas deixam o ar menos transparente?",
            "Qual o efeito das partículas sobre a visibilidade?",
            "Como a poluição particulada influencia a transparência atmosférica?",
            "Partículas suspensas podem dificultar a visão a distância?",
            "Existe relação entre partículas finas e névoa de poluição?",
            "O material particulado pode diminuir a visibilidade atmosférica?",
            "Por que o acúmulo de partículas finas pode dificultar a observação de objetos distantes?"
        ]
    },
    {
        "numero": 33,
        "tema": "Formacao de ozonio troposferico",
        "fontes": ["EPA04"],
        "resposta": (
            "O ozônio troposférico é formado por reações "
            "envolvendo óxidos de nitrogênio e compostos "
            "orgânicos voláteis na presença de luz solar."
        ),
        "perguntas": [
            "Como se forma o ozônio troposférico?",
            "Qual a origem do ozônio próximo à superfície?",
            "Explique a formação fotoquímica do ozônio.",
            "Quais precursores participam da formação de ozônio troposférico?",
            "Como NOx e compostos orgânicos voláteis formam ozônio?",
            "O ozônio troposférico é produzido por reações atmosféricas?",
            "Qual o papel da luz solar na formação de ozônio?",
            "Como é produzido o ozônio ao nível do solo?",
            "Quais substâncias reagem sob influência da radiação solar para produzir ozônio próximo ao solo?"
        ]
    },
    {
        "numero": 34,
        "tema": "Umidade e sensores",
        "fontes": ["EPA05"],
        "resposta": (
            "A umidade elevada pode interferir nas medições "
            "de alguns sensores de qualidade do ar."
        ),
        "perguntas": [
            "Como a umidade interfere nos sensores ambientais?",
            "A umidade elevada pode afetar a leitura dos sensores?",
            "Sensores de qualidade do ar sofrem interferência da umidade?",
            "Qual a influência da umidade nas medições dos sensores?",
            "A umidade pode comprometer a exatidão de um sensor?",
            "Sensores atmosféricos podem apresentar erros com umidade alta?",
            "O excesso de umidade altera medições ambientais?",
            "Por que é importante considerar a umidade ao utilizar sensores?",
            "Condições de elevada umidade podem causar leituras imprecisas em sensores de poluentes?"
        ]
    },
    {
        "numero": 35,
        "tema": "Calibracao de sensores",
        "fontes": ["EPA05"],
        "resposta": (
            "A calibração permite ajustar a resposta de um "
            "sensor com base em uma referência para melhorar "
            "a exatidão das medições."
        ),
        "perguntas": [
            "Por que calibrar sensores ambientais?",
            "Qual é a finalidade da calibração de sensores?",
            "Como melhorar a exatidão de um sensor por calibração?",
            "O que significa calibrar um sensor ambiental?",
            "Por que comparar sensores com instrumentos de referência?",
            "Qual a importância da calibração no monitoramento do ar?",
            "A calibração pode melhorar medições ambientais?",
            "Para que serve o ajuste de um sensor por referência?",
            "Qual procedimento permite ajustar a resposta instrumental utilizando uma medição de referência?"
        ]
    },
    {
        "numero": 36,
        "tema": "Estagnacao atmosferica",
        "fontes": ["EPA06"],
        "resposta": (
            "Condições de pouco vento podem dificultar a "
            "dispersão e favorecer o acúmulo de poluentes."
        ),
        "perguntas": [
            "O que acontece com os poluentes quando há pouco vento?",
            "A ausência de vento favorece o acúmulo de poluição?",
            "Como a estagnação atmosférica afeta a concentração de poluentes?",
            "Por que os poluentes podem se acumular em dias sem vento?",
            "Pouca ventilação atmosférica dificulta a dispersão?",
            "Qual a consequência de ventos fracos para o acúmulo de poluentes?",
            "Como condições de ar parado influenciam a dispersão atmosférica?",
            "Poluentes podem se acumular quando o ar está pouco ventilado?",
            "Por que condições atmosféricas calmas podem favorecer concentrações elevadas de contaminantes?"
        ]
    }
]

# =====================================
# 3. INTEGRIDADE DOS CORPORA ANTERIORES
# =====================================

def carregar(pasta, nome):

    bruto = (pasta / f"{nome}.jsonl").read_bytes()

    manifesto = json.loads(
        (pasta / "manifesto.json").read_text(
            encoding="utf-8-sig"
        )
    )

    assert hashlib.sha256(bruto).hexdigest() == (
        manifesto["conjuntos"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = carregar(ORIGEM, "treino")
validacao = carregar(ORIGEM, "validacao")

assert len(treino) == 288
assert len(validacao) == 24

def normalizar(texto):

    texto = unicodedata.normalize(
        "NFC", texto
    ).casefold()

    return re.sub(
        r"[\W_]+", " ", texto
    ).strip()

# Os testes antigos sao consultados apenas
# para evitar duplicatas, nunca para treinamento.

vistas = {
    normalizar(r["pergunta"])
    for nome in ["treino", "validacao", "teste"]
    for r in carregar(ORIGEM, nome)
}

v04 = BASE / "gold/versao_04_avaliacao"

for nome in [
    "calibracao_externa",
    "teste_dominio",
    "teste_externo"
]:

    vistas.update(
        normalizar(r["pergunta"])
        for r in carregar(v04, nome)
    )

# =====================================
# 4. CAMADA SILVER
# =====================================

novos = []

for item in lote:

    assert len(item["perguntas"]) == 9

    numero = item["numero"]

    conceito = f"<CONCEITO_{numero:02d}>"

    for fonte in item["fontes"]:
        assert fonte in fontes

    for i, pergunta in enumerate(
        item["perguntas"], start=1
    ):

        pergunta = unicodedata.normalize(
            "NFC", pergunta
        ).strip()

        chave = normalizar(pergunta)

        if chave in vistas:

            raise ValueError(
                "Pergunta duplicada: " + pergunta
            )

        vistas.add(chave)

        conjunto = (
            "validacao" if i == 9
            else "treino"
        )

        resposta = unicodedata.normalize(
            "NFC", item["resposta"]
        ).strip()

        texto = (
            f"Pergunta: {pergunta}\n"
            f"Resposta: {resposta}"
        )

        novos.append({
            "id": f"INST_{numero:03d}_V05_{i:02d}",
            "grupo_semantico": f"INST_{numero:03d}",
            "conceito": conceito,
            "tema": item["tema"],
            "pergunta": pergunta,
            "resposta": resposta,
            "texto": texto,
            "sha256_texto": hashlib.sha256(
                texto.encode("utf-8")
            ).hexdigest(),
            "fontes": [
                fontes[f] for f in item["fontes"]
            ],
            "conjunto": conjunto,
            "origem": "sintetico_fundamentado_em_fontes",
            "revisao_humana": "pendente"
        })

# =====================================
# 5. CAMADA GOLD
# =====================================

treino += [
    r for r in novos
    if r["conjunto"] == "treino"
]

validacao += [
    r for r in novos
    if r["conjunto"] == "validacao"
]

conceitos = {
    r["conceito"]
    for r in treino
}

assert len(conceitos) == 36
assert len(treino) == 384
assert len(validacao) == 36

assert not (
    {normalizar(r["pergunta"]) for r in treino}
    &
    {normalizar(r["pergunta"]) for r in validacao}
)

# Verifica consistencia das respostas canonicas.

respostas = {}

for item in treino + validacao:

    conceito = item["conceito"]
    resposta = item["resposta"]

    if conceito in respostas:
        assert respostas[conceito] == resposta

    respostas[conceito] = resposta

# Nao sobrescrever versoes existentes.

for pasta in [BRONZE, SILVER, GOLD]:

    if pasta.exists():
        raise FileExistsError(pasta)

for pasta in [BRONZE, SILVER, GOLD]:
    pasta.mkdir(parents=True)

def salvar_json(caminho, dados):

    caminho.write_text(
        json.dumps(
            dados,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

def salvar_jsonl(caminho, dados):

    bruto = "".join(
        json.dumps(r, ensure_ascii=False) + "\n"
        for r in dados
    ).encode("utf-8")

    caminho.write_bytes(bruto)

    return {
        "registros": len(dados),
        "sha256": hashlib.sha256(bruto).hexdigest()
    }

salvar_json(
    BRONZE / "fontes.json",
    fontes
)

salvar_json(
    BRONZE / "lote_original.json",
    lote
)

salvar_jsonl(
    SILVER / "registros_normalizados.jsonl",
    novos
)

manifesto = {
    "projeto": "AERIS",
    "versao": "05_lote01",
    "origem": "versao_03_conceitual",
    "conceitos": len(conceitos),
    "novos_conceitos": 12,
    "natureza": "corpus instrucional experimental",
    "revisao_humana_lote_novo": "pendente",
    "fontes": fontes,
    "limitacoes": [
        "Perguntas sinteticas assistidas por IA.",
        "Respostas novas fundamentadas em fontes tecnicas.",
        "Validacao composta por reformulacoes.",
        "Nao representa conhecimento irrestrito.",
        "Novo teste humano independente ainda necessario."
    ],
    "conjuntos": {}
}

for nome, dados in [
    ("treino", treino),
    ("validacao", validacao)
]:

    manifesto["conjuntos"][nome] = salvar_jsonl(
        GOLD / f"{nome}.jsonl",
        dados
    )

salvar_json(
    GOLD / "manifesto.json",
    manifesto
)

print("\n--- CORPUS V05: LOTE 01 ---")
print("Fontes:", len(fontes))
print("Novos conceitos:", len(lote))
print("Total de conceitos:", len(conceitos))
print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Duplicatas normalizadas: ZERO")
print("Consistencia das respostas: OK")
print("Revisao humana: PENDENTE")

print("\n--- DISTRIBUICAO DOS CONCEITOS ---")

for conceito, quantidade in sorted(
    Counter(
        r["conceito"] for r in treino
    ).items()
):

    print(conceito, ":", quantidade)

print("\nBronze:", BRONZE)
print("Silver:", SILVER)
print("Gold:", GOLD)
