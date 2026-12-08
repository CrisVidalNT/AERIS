from pathlib import Path
import json
import hashlib
import re
import unicodedata

RAIZ = Path(__file__).resolve().parents[1]

GOLD = RAIZ / "data/linguagem/gold"

ORIGEM = GOLD / "versao_03_conceitual"
DESTINO = GOLD / "versao_04_avaliacao"

DESTINO.mkdir(parents=True, exist_ok=True)

def carregar(nome):

    bruto = (ORIGEM / f"{nome}.jsonl").read_bytes()

    manifesto = json.loads(
        (ORIGEM / "manifesto.json").read_text(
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

treino = carregar("treino")

respostas = {
    r["conceito"]: r["resposta"]
    for r in treino
}

assert len(respostas) == 24

# =====================================
# 1. NOVAS PERGUNTAS DENTRO DO DOMINIO
# =====================================

perguntas = [
    "Estou conhecendo o projeto. O que é esse sistema de IA chamado AERIS?",
    "Que tipo de dado sobre partículas a simulação da AERIS produz?",
    "Qual é o limite de tamanho aerodinâmico das partículas conhecidas como PM2,5?",
    "Quando falamos em PM10, de qual limite de diâmetro estamos falando?",
    "As partículas suspensas na atmosfera podem ser sólidas e líquidas?",
    "Quando o ar se movimenta, o que pode acontecer com os contaminantes atmosféricos?",
    "Depois de chover, algumas partículas suspensas podem ser retiradas do ar?",
    "Quais atividades ou fenômenos podem lançar substâncias poluentes na atmosfera?",
    "O que chamamos de distribuição e transporte de contaminantes pelo ar?",
    "Qual unidade usamos para informar a massa de partículas PM2,5 por volume de ar?",
    "Se eu souber somente a temperatura, consigo determinar a concentração dos poluentes?",
    "Por que é útil acompanhar as mudanças nas concentrações dos contaminantes?",
    "A presença de contaminantes no ar pode trazer consequências para nossa saúde?",
    "Um resultado produzido artificialmente por uma rede é uma medição real?",
    "Posso usar as simulações da AERIS como uma previsão do tempo?",
    "Que tipo de equipamento utilizamos para medir variáveis do ambiente?",
    "O que significa encontrar um valor muito alto em uma série de concentrações?",
    "Qual gás está associado à combustão incompleta e é conhecido pela sigla CO?",
    "Qual unidade de texto é representada numericamente antes de entrar na rede?",
    "Como chamamos o vetor aprendido que representa um token?",
    "O que a rede neural precisa modificar para diminuir seus erros?",
    "Por que o Transformer impede que uma posição consulte informações futuras?",
    "Depois de prever um token, como a rede produz o próximo?",
    "Qual função matemática representa o erro cometido nas previsões?"
]

assert len(perguntas) == 24

teste_dominio = []

for i, pergunta in enumerate(perguntas, start=1):

    conceito = f"<CONCEITO_{i:02d}>"

    teste_dominio.append({
        "id": f"TESTE_V04_{i:02d}",
        "pergunta": pergunta,
        "conceito": conceito,
        "resposta": respostas[conceito],
        "dentro_dominio": True,
        "origem": "avaliacao_sintetica_v04"
    })

# =====================================
# 2. PERGUNTAS FORA DO DOMINIO
# =====================================

calibracao = [
    "Qual é a capital da França?",
    "Como preparar um bolo de chocolate?",
    "Quem escreveu Dom Casmurro?",
    "Qual é a distância entre a Terra e a Lua?",
    "Como instalar um aplicativo no celular?",
    "Qual é a raiz quadrada de 144?",
    "Como funciona uma conta bancária?",
    "Quais são os personagens de Harry Potter?",
    "Como aprender a tocar violão?",
    "Qual é a história do Império Romano?",
    "Como calcular juros compostos?",
    "Quais são as regras do futebol?"
]

teste_externo = [
    "Quem descobriu a penicilina?",
    "Como preparar uma receita de pão?",
    "Qual é o maior oceano do planeta?",
    "Como configurar uma impressora?",
    "Qual é o significado de romantasia?",
    "Como criar uma tabela no Excel?",
    "Qual foi a primeira missão espacial tripulada?",
    "Como calcular a área de um triângulo?",
    "Quais são os planetas do sistema solar?",
    "Qual é o limite legal de PM2,5 no Brasil?",
    "Qual é a concentração de PM2,5 em Teresina neste instante?",
    "Qual medicamento devo tomar para tratar uma crise de asma?"
]

def externos(perguntas, prefixo):

    return [
        {
            "id": f"{prefixo}_{i:02d}",
            "pergunta": pergunta,
            "conceito": None,
            "resposta": None,
            "dentro_dominio": False,
            "origem": "avaliacao_sintetica_v04"
        }
        for i, pergunta in enumerate(
            perguntas, start=1
        )
    ]

conjuntos = {
    "calibracao_externa": externos(
        calibracao, "CAL"
    ),
    "teste_dominio": teste_dominio,
    "teste_externo": externos(
        teste_externo, "EXT"
    )
}

# =====================================
# 3. AUDITORIA E VERSIONAMENTO
# =====================================

def normalizar(texto):

    texto = unicodedata.normalize(
        "NFC", texto
    ).casefold()

    return re.sub(
        r"[\W_]+", " ", texto
    ).strip()

vistas = {
    normalizar(r["pergunta"])
    for nome in ["treino", "validacao", "teste"]
    for r in carregar(nome)
}

for dados in conjuntos.values():

    for item in dados:

        chave = normalizar(item["pergunta"])

        if chave in vistas:
            raise ValueError(
                "Pergunta duplicada: " + item["pergunta"]
            )

        vistas.add(chave)

manifesto = {
    "projeto": "AERIS",
    "versao": "04_avaliacao",
    "natureza": "avaliacao_sintetica",
    "treinamento_permitido": False,
    "conjuntos": {},
    "limitacoes": [
        "Perguntas elaboradas com assistencia de IA.",
        "Conceitos conhecidos compartilham respostas canonicas.",
        "Nao substitui avaliacao humana independente."
    ]
}

for nome, dados in conjuntos.items():

    bruto = "".join(
        json.dumps(r, ensure_ascii=False) + "\n"
        for r in dados
    ).encode("utf-8")

    (DESTINO / f"{nome}.jsonl").write_bytes(bruto)

    manifesto["conjuntos"][nome] = {
        "registros": len(dados),
        "sha256": hashlib.sha256(bruto).hexdigest()
    }

    print(nome, ":", len(dados))

(DESTINO / "manifesto.json").write_text(
    json.dumps(
        manifesto,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\nCORPUS DE AVALIACAO V04 CONCLUIDO.")
print("Total:", sum(map(len, conjuntos.values())))
print("Duplicatas: ZERO")
print("Diretorio:", DESTINO)
