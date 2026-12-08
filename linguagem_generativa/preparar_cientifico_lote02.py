from pathlib import Path
from collections import Counter

import hashlib
import json
import re
import unicodedata

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "data/linguagem"

ORIGEM = BASE / "gold/versao_05_lote01"

BRONZE = BASE / "bronze/cientifico_lote_02"
SILVER = BASE / "silver/cientifico_lote_02"
GOLD = BASE / "gold/versao_05_lote02"

# =====================================
# 1. FONTES TECNICAS
# =====================================

fontes = {
    "EPA07": {
        "instituicao": "US EPA",
        "titulo": "Sulfur Dioxide Basics",
        "url": "https://www.epa.gov/so2-pollution/sulfur-dioxide-basics"
    },
    "EPA08": {
        "instituicao": "US EPA",
        "titulo": "Basic Information about NO2",
        "url": "https://www.epa.gov/no2-pollution/basic-information-about-no2"
    },
    "EPA09": {
        "instituicao": "US EPA",
        "titulo": "PM2.5 Precursor Demonstration Guidance",
        "url": "https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P100YD1Q.TXT"
    },
    "EPA10": {
        "instituicao": "US EPA",
        "titulo": "Progress Report - Atmospheric Deposition",
        "url": "https://www.epa.gov/power-sector/progress-report-atmospheric-deposition"
    },
    "EPA11": {
        "instituicao": "US EPA",
        "titulo": "What is Acid Rain?",
        "url": "https://www.epa.gov/acidrain/what-acid-rain"
    },
    "NOAA01": {
        "instituicao": "NOAA / NWS",
        "titulo": "What is a temperature inversion?",
        "url": "https://www.weather.gov/lmk/inversion"
    },
    "NOAA02": {
        "instituicao": "NOAA Physical Sciences Laboratory",
        "titulo": "Air Quality",
        "url": "https://psl.noaa.gov/psd3/boundary/air_quality/index.html"
    },
    "NOAA03": {
        "instituicao": "NOAA Air Resources Laboratory",
        "titulo": "Vertical Mixing",
        "url": "https://www.ready.noaa.gov/faq_r7.php"
    },
    "UDEQ01": {
        "instituicao": "Utah Department of Environmental Quality",
        "titulo": "Frequently Asked Questions - Utah's Inversion",
        "url": "https://deq.utah.gov/daq/frequently-asked-questions-utahs-inversion"
    }
}

# =====================================
# 2. CONHECIMENTO CIENTIFICO
# =====================================

# Estrutura:
# ID, tema, fontes, resposta, perguntas.
# Oito perguntas de treino e uma de validacao.

lote = [
    (
        37,
        "Fontes de SO2",
        ["EPA07"],
        "O dióxido de enxofre pode ser emitido pela queima de combustíveis que contêm enxofre, por processos industriais e por vulcões.",
        """
Quais são as fontes de dióxido de enxofre?
De onde vem o SO2 atmosférico?
Como o dióxido de enxofre chega ao ar?
Que atividades emitem SO2?
Vulcões podem liberar dióxido de enxofre?
A queima de combustíveis com enxofre pode gerar SO2?
Quais processos produzem emissões de dióxido de enxofre?
Cite origens naturais e industriais de SO2.
Que fontes podem contribuir para a presença de dióxido de enxofre na atmosfera?
"""
    ),
    (
        38,
        "Fontes de NO2",
        ["EPA08"],
        "O dióxido de nitrogênio está associado principalmente à combustão de combustíveis, incluindo emissões de veículos e instalações industriais.",
        """
Quais são as fontes de dióxido de nitrogênio?
Como o NO2 chega à atmosfera?
De onde vem o NO2 presente no ar?
Veículos podem contribuir para emissões de dióxido de nitrogênio?
Quais atividades liberam NO2?
A combustão está relacionada à formação de dióxido de nitrogênio?
Cite fontes atmosféricas de NO2.
Que processos de combustão contribuem para o NO2?
Qual é a principal origem das emissões atmosféricas de dióxido de nitrogênio?
"""
    ),
    (
        39,
        "Amônia e material particulado",
        ["EPA09", "EPA10"],
        "A amônia pode reagir com espécies ácidas na atmosfera, formando sais de amônio que contribuem para o material particulado fino.",
        """
Como a amônia contribui para o PM2,5?
Qual o papel da amônia na formação de partículas?
NH3 pode contribuir para o material particulado secundário?
Por que a amônia é considerada precursora de partículas?
Como a amônia participa da química dos aerossóis?
A amônia pode formar sais presentes no material particulado?
Qual a influência de NH3 na formação de partículas finas?
Explique a participação da amônia no PM2,5 secundário.
Como um gás alcalino como a amônia pode contribuir para a massa de partículas atmosféricas?
"""
    ),
    (
        40,
        "Formação de sulfato de amônio",
        ["EPA09"],
        "O sulfato de amônio pode ser formado pela reação entre amônia e ácido sulfúrico produzido pela oxidação atmosférica do SO2.",
        """
Como se forma o sulfato de amônio atmosférico?
Qual é a origem do sulfato de amônio no ar?
Explique a formação de sulfato de amônio.
Quais reagentes formam sulfato de amônio na atmosfera?
Como o SO2 contribui para a formação de sulfato de amônio?
Qual a relação entre ácido sulfúrico e amônia na formação de sulfato?
Como ocorre a produção atmosférica de sulfato de amônio?
Que processo químico pode gerar sulfato de amônio particulado?
Como a oxidação do dióxido de enxofre e a presença de amônia favorecem a formação de sulfato de amônio?
"""
    ),
    (
        41,
        "Formação de nitrato de amônio",
        ["EPA09"],
        "O nitrato de amônio pode ser formado pela reação entre amônia e ácido nítrico produzido a partir dos óxidos de nitrogênio.",
        """
Como se forma o nitrato de amônio atmosférico?
Qual a origem do nitrato de amônio particulado?
Explique a formação de nitrato de amônio no ar.
Quais reagentes formam nitrato de amônio atmosférico?
Como os NOx contribuem para o nitrato de amônio?
Qual a relação entre ácido nítrico e amônia na formação de nitrato?
Como ocorre a produção atmosférica de nitrato de amônio?
Que processo químico pode gerar nitrato de amônio particulado?
Como os óxidos de nitrogênio e a amônia participam da formação de nitrato de amônio?
"""
    ),
    (
        42,
        "Aerossóis orgânicos secundários",
        ["EPA09"],
        "Aerossóis orgânicos secundários podem surgir da oxidação de compostos orgânicos voláteis, formando produtos que passam para a fase particulada.",
        """
O que são aerossóis orgânicos secundários?
Como se formam aerossóis orgânicos secundários?
Qual a origem das partículas orgânicas secundárias?
Como os compostos orgânicos voláteis produzem aerossóis secundários?
Explique a formação de aerossóis orgânicos secundários.
Qual o papel da oxidação de compostos orgânicos voláteis na formação de partículas?
Como surgem partículas orgânicas por transformações atmosféricas?
O que caracteriza a formação secundária de aerossóis orgânicos?
Como produtos da oxidação de gases orgânicos podem contribuir para partículas na atmosfera?
"""
    ),
    (
        43,
        "Inversão térmica",
        ["NOAA01", "UDEQ01"],
        "Na inversão térmica, a temperatura aumenta com a altitude em uma camada atmosférica, o que pode reduzir a mistura vertical e favorecer o acúmulo de poluentes.",
        """
O que é inversão térmica?
Como a inversão térmica afeta a poluição?
Explique o fenômeno da inversão térmica.
Por que a inversão térmica dificulta a dispersão de poluentes?
Como uma camada de ar quente acima do ar frio influencia a poluição?
Qual é a relação entre inversão térmica e mistura vertical?
A inversão de temperatura pode favorecer concentrações elevadas de poluentes?
Como ocorre uma inversão térmica atmosférica?
O que acontece com a dispersão quando a temperatura aumenta com a altitude em uma camada próxima à superfície?
"""
    ),
    (
        44,
        "Camada limite atmosférica",
        ["NOAA02", "NOAA03"],
        "A camada limite atmosférica é a região inferior da atmosfera diretamente influenciada pela superfície terrestre.",
        """
O que é a camada limite atmosférica?
Defina camada limite da atmosfera.
Qual região atmosférica é influenciada pela superfície terrestre?
Explique o conceito de camada limite atmosférica.
O que caracteriza a camada limite planetária?
Qual é a região inferior da atmosfera influenciada pelo solo?
Como definir a camada limite planetária?
O que significa camada limite na meteorologia?
Como chamamos a região atmosférica diretamente afetada pelas interações com a superfície?
"""
    ),
    (
        45,
        "Turbulência atmosférica",
        ["NOAA02", "NOAA03"],
        "A turbulência atmosférica favorece a mistura do ar e pode contribuir para a diluição e redistribuição dos poluentes.",
        """
Como a turbulência influencia a poluição?
Qual é o papel da turbulência na mistura atmosférica?
A turbulência pode favorecer a diluição de poluentes?
Explique o efeito da turbulência sobre contaminantes atmosféricos.
Como movimentos turbulentos redistribuem poluentes?
Qual a influência da mistura turbulenta na dispersão?
A turbulência ajuda a misturar o ar atmosférico?
Como a turbulência contribui para a redistribuição da poluição?
De que forma movimentos turbulentos podem alterar a distribuição dos contaminantes presentes no ar?
"""
    ),
    (
        46,
        "Deposição seca",
        ["EPA10", "EPA11"],
        "A deposição seca é a transferência de gases ou partículas da atmosfera para superfícies sem a participação direta da precipitação.",
        """
O que é deposição seca?
Defina deposição atmosférica seca.
Como ocorre a deposição seca de poluentes?
Poluentes podem ser depositados sem chuva?
Explique a deposição seca de partículas e gases.
O que caracteriza a remoção atmosférica por deposição seca?
Como poluentes chegam às superfícies sem precipitação?
Qual é o significado de deposição seca?
Como chamamos a transferência de contaminantes atmosféricos para superfícies na ausência de precipitação?
"""
    ),
    (
        47,
        "Formação da chuva ácida",
        ["EPA10", "EPA11"],
        "A chuva ácida pode resultar de transformações atmosféricas do dióxido de enxofre e dos óxidos de nitrogênio, que originam compostos ácidos.",
        """
Como se forma a chuva ácida?
Quais poluentes contribuem para a chuva ácida?
Explique a origem da chuva ácida.
Qual a relação entre SO2, NOx e chuva ácida?
Que gases são precursores da precipitação ácida?
Como reações atmosféricas podem produzir chuva ácida?
O que provoca a formação de compostos ácidos na chuva?
De onde vêm os ácidos presentes na precipitação ácida?
Como transformações de óxidos de enxofre e nitrogênio podem modificar a acidez da precipitação?
"""
    ),
    (
        48,
        "Topografia e dispersão",
        ["UDEQ01", "NOAA02"],
        "A topografia pode modificar a circulação do ar, e vales cercados por montanhas podem favorecer o acúmulo de poluentes em determinadas condições meteorológicas.",
        """
Como a topografia afeta a dispersão de poluentes?
Qual a influência do relevo sobre a poluição atmosférica?
Por que poluentes podem se acumular em vales?
Montanhas podem modificar a circulação atmosférica?
Como o relevo interfere no transporte de contaminantes?
Qual a relação entre vales e acúmulo de poluentes?
A configuração do terreno pode dificultar a dispersão atmosférica?
Como barreiras topográficas influenciam a ventilação do ar?
Por que cidades situadas em vales podem apresentar dificuldades de dispersão em certas condições meteorológicas?
"""
    )
]

# =====================================
# 3. INTEGRIDADE E NORMALIZACAO
# =====================================

def sha256(bruto):
    return hashlib.sha256(bruto).hexdigest()

def carregar(pasta, nome):

    manifesto = json.loads(
        (pasta / "manifesto.json").read_text(
            encoding="utf-8-sig"
        )
    )

    bruto = (pasta / f"{nome}.jsonl").read_bytes()

    assert sha256(bruto) == (
        manifesto["conjuntos"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

def normalizar(texto):

    texto = unicodedata.normalize(
        "NFC", texto
    ).casefold()

    return re.sub(
        r"[\W_]+", " ", texto
    ).strip()

treino = carregar(ORIGEM, "treino")
validacao = carregar(ORIGEM, "validacao")

assert len(treino) == 384
assert len(validacao) == 36
assert len(lote) == 12

vistas = {
    normalizar(r["pergunta"])
    for r in treino + validacao
}

reservados = [
    (
        BASE / "gold/versao_03_conceitual",
        ["teste"]
    ),
    (
        BASE / "gold/versao_04_avaliacao",
        [
            "calibracao_externa",
            "teste_dominio",
            "teste_externo"
        ]
    )
]

for pasta, conjuntos in reservados:

    for conjunto in conjuntos:

        vistas.update(
            normalizar(r["pergunta"])
            for r in carregar(pasta, conjunto)
        )

# =====================================
# 4. CAMADA SILVER
# =====================================

novos = []

for numero, tema, refs, resposta, bloco in lote:

    perguntas = [
        unicodedata.normalize("NFC", p.strip())
        for p in bloco.splitlines()
        if p.strip()
    ]

    assert len(perguntas) == 9

    assert all(
        fonte in fontes for fonte in refs
    )

    resposta = unicodedata.normalize(
        "NFC", resposta
    ).strip()

    conceito = f"<CONCEITO_{numero:02d}>"

    for i, pergunta in enumerate(
        perguntas, start=1
    ):

        chave = normalizar(pergunta)

        if chave in vistas:
            raise ValueError(
                "Pergunta duplicada: " + pergunta
            )

        vistas.add(chave)

        conjunto = (
            "validacao" if i == 9 else "treino"
        )

        texto = (
            f"Pergunta: {pergunta}\n"
            f"Resposta: {resposta}"
        )

        novos.append({
            "id": f"INST_{numero:03d}_V05_{i:02d}",
            "grupo_semantico": f"INST_{numero:03d}",
            "conceito": conceito,
            "tema": tema,
            "pergunta": pergunta,
            "resposta": resposta,
            "texto": texto,
            "sha256_texto": sha256(
                texto.encode("utf-8")
            ),
            "fontes": [
                fontes[f] for f in refs
            ],
            "conjunto": conjunto,
            "origem": "sintetico_fundamentado_em_fontes",
            "revisao_humana": "pendente"
        })

# =====================================
# 5. CONSOLIDACAO GOLD
# =====================================

treino += [
    r for r in novos
    if r["conjunto"] == "treino"
]

validacao += [
    r for r in novos
    if r["conjunto"] == "validacao"
]

assert len(treino) == 480
assert len(validacao) == 48

conceitos = {
    r["conceito"]
    for r in treino
}

assert len(conceitos) == 48

assert not (
    {normalizar(r["pergunta"]) for r in treino}
    &
    {normalizar(r["pergunta"]) for r in validacao}
)

respostas = {}

for item in treino + validacao:

    conceito = item["conceito"]
    resposta = item["resposta"]

    if conceito in respostas:

        assert respostas[conceito] == resposta

    respostas[conceito] = resposta

# =====================================
# 6. VERSIONAMENTO DAS CAMADAS
# =====================================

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
        "sha256": sha256(bruto)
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

manifesto_anterior = json.loads(
    (ORIGEM / "manifesto.json").read_text(
        encoding="utf-8-sig"
    )
)

catalogo = {
    **manifesto_anterior["fontes"],
    **fontes
}

manifesto = {
    "projeto": "AERIS",
    "versao": "05_lote02",
    "origem": "versao_05_lote01",
    "conceitos": len(conceitos),
    "novos_conceitos": 12,
    "fontes": catalogo,
    "hashes_origem": manifesto_anterior["conjuntos"],
    "natureza": "corpus instrucional experimental",
    "revisao_humana_lote_novo": "pendente",
    "limitacoes": [
        "Perguntas sinteticas assistidas por IA.",
        "Respostas canonicas compartilhadas.",
        "Revisao humana ainda pendente.",
        "Teste independente ainda necessario."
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

print("\n--- CORPUS V05: LOTE 02 ---")

print("Novas fontes:", len(fontes))
print("Fontes catalogadas nos lotes:", len(catalogo))
print("Novos conceitos:", len(lote))
print("Total de conceitos:", len(conceitos))
print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Duplicatas normalizadas: ZERO")
print("Consistencia das respostas: OK")
print("Revisao humana: PENDENTE")

print("\nBronze:", BRONZE)
print("Silver:", SILVER)
print("Gold:", GOLD)
