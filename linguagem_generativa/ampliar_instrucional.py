from pathlib import Path
import json
import hashlib
import unicodedata

RAIZ = Path(__file__).resolve().parents[1]

GOLD = RAIZ / "data/linguagem/gold"
ORIGEM = GOLD / "versao_01"
DESTINO = GOLD / "versao_02_instrucional"

DESTINO.mkdir(parents=True, exist_ok=True)

registros = [
    json.loads(linha)
    for linha in (ORIGEM / "treino.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if linha.strip()
]

originais = [
    r for r in registros
    if r.get("tipo") == "pergunta_resposta"
]

assert len(originais) == 24

# Tres variantes de treino e uma de validacao
# para cada conceito do corpus instrucional.

variantes = [
    [
        "Para que serve a AERIS?",
        "Como podemos definir a AERIS?",
        "Qual é a finalidade da AERIS?",
        "Como você descreve o sistema AERIS?"
    ],
    [
        "O que o sistema AERIS gera?",
        "Quais cenários a AERIS produz?",
        "O que podemos simular com a AERIS?",
        "Que tipo de simulação a AERIS realiza?"
    ],
    [
        "Qual é a definição de PM2,5?",
        "Como podemos definir o PM2,5?",
        "O que significa PM2,5?",
        "Qual é o tamanho das partículas PM2,5?"
    ],
    [
        "O que significa PM10?",
        "Como se define o PM10?",
        "Qual é a definição de PM10?",
        "Qual é o diâmetro das partículas PM10?"
    ],
    [
        "Como definir material particulado?",
        "O que significa material particulado?",
        "De que é composto o material particulado?",
        "Como podemos caracterizar o material particulado?"
    ],
    [
        "Qual é o papel do vento na dispersão?",
        "O vento pode dispersar poluentes?",
        "Como o vento transporta os poluentes?",
        "De que maneira o vento afeta a dispersão atmosférica?"
    ],
    [
        "A chuva remove partículas do ar?",
        "Qual é o efeito da chuva sobre as partículas?",
        "Como a chuva interfere no material particulado?",
        "De que maneira a precipitação atua sobre as partículas?"
    ],
    [
        "De onde vêm os poluentes atmosféricos?",
        "O que pode emitir poluentes no ar?",
        "Quais atividades produzem poluição do ar?",
        "Quais são as possíveis origens dos poluentes?"
    ],
    [
        "Como definir dispersão atmosférica?",
        "O que significa dispersão dos poluentes?",
        "Como podemos explicar a dispersão atmosférica?",
        "Em que consiste a dispersão dos poluentes?"
    ],
    [
        "Como se expressa a concentração de PM2,5?",
        "Em que unidade se mede o PM2,5?",
        "Qual unidade representa a concentração de partículas finas?",
        "Como indicar a unidade de medida do PM2,5?"
    ],
    [
        "A poluição depende apenas da temperatura?",
        "A temperatura é o único fator da poluição?",
        "A concentração depende somente da temperatura?",
        "Podemos determinar a poluição apenas pela temperatura?"
    ],
    [
        "Qual é a função do monitoramento do ar?",
        "Para que serve monitorar os poluentes?",
        "Qual é a importância do monitoramento atmosférico?",
        "O que podemos acompanhar ao monitorar o ar?"
    ],
    [
        "Os poluentes prejudicam a saúde?",
        "A exposição à poluição faz mal à saúde?",
        "Quais são os efeitos dos poluentes na saúde?",
        "A exposição ao ar poluído pode afetar a saúde humana?"
    ],
    [
        "O que significa cenário sintético?",
        "Como definir uma simulação sintética?",
        "Um cenário sintético é uma observação real?",
        "Como podemos caracterizar um cenário sintético?"
    ],
    [
        "A AERIS faz previsão meteorológica?",
        "A AERIS gera previsões do tempo?",
        "O modelo ambiental prevê o tempo?",
        "Os cenários da AERIS são previsões meteorológicas?"
    ],
    [
        "Para que serve um sensor ambiental?",
        "Como podemos definir um sensor ambiental?",
        "Qual é a função de um sensor ambiental?",
        "O que caracteriza um sensor utilizado no ambiente?"
    ],
    [
        "O que significa pico de concentração?",
        "Como definir um pico de poluição?",
        "O que representa um pico de concentração?",
        "Como podemos caracterizar um pico de concentração?"
    ],
    [
        "Como definir o monóxido de carbono?",
        "O que significa CO?",
        "Como pode ser produzido o monóxido de carbono?",
        "Qual é a origem do gás monóxido de carbono?"
    ],
    [
        "O que um token representa?",
        "Como se define um token na AERIS?",
        "Qual é a unidade de tokenização do modelo?",
        "O que representa cada token deste Transformer?"
    ],
    [
        "Qual é a definição de embedding?",
        "Como definir um embedding?",
        "O que significa embedding na rede neural?",
        "Como podemos caracterizar um embedding?"
    ],
    [
        "Como ocorre o aprendizado do Transformer?",
        "O que o Transformer ajusta ao aprender?",
        "Como o modelo reduz o erro das previsões?",
        "De que maneira ocorre a aprendizagem do Transformer?"
    ],
    [
        "Para que serve a atenção causal?",
        "Qual é a função da atenção causal?",
        "O que a atenção causal bloqueia?",
        "Como a atenção causal trata as posições futuras?"
    ],
    [
        "Como funciona a geração de texto?",
        "Como o Transformer produz caracteres?",
        "Como ocorre a geração textual?",
        "De que maneira o modelo continua uma sequência?"
    ],
    [
        "Para que serve a função de perda?",
        "O que a função de perda mede?",
        "Qual é a finalidade da loss?",
        "O que representa a função de perda durante o treinamento?"
    ]
]

assert len(variantes) == len(originais)

def normalizar(texto):
    return unicodedata.normalize("NFC", texto).strip()

def hash_texto(texto):
    return hashlib.sha256(
        texto.encode("utf-8")
    ).hexdigest()

treino = []
validacao = []
perguntas_vistas = set()

for original, grupo in zip(originais, variantes):

    pergunta, resposta = original["texto"].split(
        "\nResposta: ", 1
    )

    pergunta = pergunta.removeprefix("Pergunta: ")

    perguntas = [pergunta] + grupo

    print("\nConceito:", pergunta)

    for i, p in enumerate(perguntas):

        p = normalizar(p)
        chave = p.casefold()

        if chave in perguntas_vistas:
            raise RuntimeError(
                "Pergunta duplicada: " + p
            )

        perguntas_vistas.add(chave)

        conjunto = (
            "validacao" if i == 4 else "treino"
        )

        texto = (
            f"Pergunta: {p}\nResposta: {resposta}"
        )

        registro = {
            "id": f"{original['id']}_VAR_{i}",
            "grupo_semantico": original["id"],
            "pergunta": p,
            "resposta": resposta,
            "texto": texto,
            "conjunto": conjunto,
            "origem": "variacao_instrucional_sintetica",
            "sha256_texto": hash_texto(texto)
        }

        if conjunto == "treino":
            treino.append(registro)
        else:
            validacao.append(registro)

        print(conjunto, ":", p)

assert len(treino) == 96
assert len(validacao) == 24

manifesto = {
    "projeto": "AERIS",
    "versao": "02_instrucional",
    "corpus_base": "versao_01",
    "grupos_semanticos": 24,
    "limitacao": (
        "Validacao de novas formulacoes de conceitos "
        "conhecidos, nao de conhecimentos ineditos."
    ),
    "conjuntos": {}
}

for nome, dados in [
    ("treino", treino),
    ("validacao", validacao)
]:

    caminho = DESTINO / f"{nome}.jsonl"

    bruto = "".join(
        json.dumps(r, ensure_ascii=False) + "\n"
        for r in dados
    ).encode("utf-8")

    caminho.write_bytes(bruto)

    manifesto["conjuntos"][nome] = {
        "registros": len(dados),
        "sha256": hashlib.sha256(bruto).hexdigest()
    }

(DESTINO / "manifesto.json").write_text(
    json.dumps(
        manifesto,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n--- CORPUS INSTRUCIONAL V02 ---")
print("Conceitos:", 24)
print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Total:", len(treino) + len(validacao))
print("Diretorio:", DESTINO)
