from pathlib import Path
import json
import hashlib
import unicodedata
import re

RAIZ = Path(__file__).resolve().parents[1]

GOLD = RAIZ / "data/linguagem/gold"

ORIGEM = GOLD / "versao_02_instrucional"
DESTINO = GOLD / "versao_03_conceitual"

DESTINO.mkdir(parents=True, exist_ok=True)

manifesto_base = json.loads(
    (ORIGEM / "manifesto.json").read_text(
        encoding="utf-8-sig"
    )
)

def carregar(nome):

    bruto = (
        ORIGEM / f"{nome}.jsonl"
    ).read_bytes()

    assert hashlib.sha256(bruto).hexdigest() == (
        manifesto_base["conjuntos"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = carregar("treino")
validacao = carregar("validacao")

originais = [
    r for r in treino
    if r["id"].endswith("_VAR_0")
]

assert len(originais) == 24
assert len(treino) == 96
assert len(validacao) == 24

# Oito novas formulacoes de treino.
# A ultima formulacao fica reservada para teste.

ampliacao = """
O que é a AERIS?|Me explique o que é a AERIS.|Apresente o sistema AERIS.|AERIS é uma inteligência artificial?|Qual sistema é chamado de AERIS?|Explique a natureza da AERIS.|Em qual área a AERIS atua?|AERIS: definição.|O que é esse sistema chamado AERIS?|Como você apresentaria a AERIS a alguém?

O que a AERIS simula?|Que informações ambientais a AERIS simula?|Quais são os cenários gerados pela AERIS?|Descreva a simulação ambiental da AERIS.|A AERIS simula material particulado?|Qual é o objeto da simulação da AERIS?|Que variável ambiental a AERIS simula?|AERIS: geração de cenários.|O que resulta da simulação da AERIS?|Que produto o simulador ambiental da AERIS entrega?

O que é PM2,5?|Defina PM2,5.|Explique as partículas PM2,5.|PM2,5: definição.|O que caracteriza o PM2,5?|Qual diâmetro define PM2,5?|Que partículas recebem o nome PM2,5?|O que representa a sigla PM2,5?|Explique o material particulado PM2,5.|Qual limite de diâmetro aerodinâmico caracteriza o PM2,5?

O que é PM10?|Defina PM10.|Explique o que são partículas PM10.|PM10: definição.|Qual dimensão caracteriza o PM10?|O que representa a sigla PM10?|Que partículas são classificadas como PM10?|Explique o material particulado PM10.|Qual diâmetro define PM10?|Até qual diâmetro aerodinâmico uma partícula pode ser classificada como PM10?

O que é material particulado?|Defina material particulado.|Explique as partículas suspensas no ar.|Material particulado: definição.|Que tipos de partículas compõem o material particulado?|O que são partículas sólidas e líquidas suspensas no ar?|Descreva o material particulado atmosférico.|Qual é a natureza do material particulado?|Explique o significado de material particulado.|Como você definiria a mistura de partículas suspensas na atmosfera?

Como o vento influencia a poluição?|Explique o efeito do vento sobre os poluentes.|O vento transporta poluentes?|Qual a influência dos ventos na dispersão?|Vento e poluição atmosférica.|Como a circulação do ar transporta poluentes?|O vento ajuda a espalhar os poluentes?|Descreva o transporte de poluentes pelo vento.|Qual é o efeito da movimentação do ar sobre os poluentes?|O que o vento pode fazer com os poluentes presentes no ar?

Como a chuva influencia a qualidade do ar?|Explique a remoção de partículas pela chuva.|A precipitação pode remover material particulado?|Chuva e qualidade do ar.|O que a chuva faz com as partículas suspensas?|Como a água da chuva remove poluentes particulados?|Qual o papel da chuva na remoção de partículas?|Descreva a influência da precipitação sobre o material particulado.|A chuva pode reduzir partículas atmosféricas?|Por que a chuva pode diminuir a quantidade de partículas suspensas?

Quais são as fontes de poluição atmosférica?|Cite fontes de poluentes atmosféricos.|Quais processos liberam poluentes no ar?|Veículos e indústrias emitem poluentes?|Liste possíveis fontes de poluição do ar.|Quais atividades geram poluentes atmosféricos?|Poluição atmosférica: fontes.|Quais são os emissores de poluentes?|Exemplifique as origens da poluição atmosférica.|Que atividades humanas e processos naturais podem liberar poluentes no ar?

O que é dispersão atmosférica?|Defina dispersão dos poluentes.|Explique a distribuição atmosférica dos poluentes.|Dispersão atmosférica: definição.|O que significa espalhamento de poluentes no ar?|Descreva o transporte e distribuição dos poluentes.|Como definir o processo de dispersão?|O que é a dispersão de poluição atmosférica?|Explique o conceito de dispersão no ar.|Como se chama o processo de transporte e distribuição de poluentes na atmosfera?

Qual é a unidade de concentração do PM2,5?|Em qual unidade expressamos PM2,5?|Qual unidade é usada para medir a concentração de PM2,5?|PM2,5: unidade de concentração.|Como representar a concentração de partículas no ar?|Qual é a unidade de medida da concentração de PM2,5?|A concentração de PM2,5 é expressa em microgramas por metro cúbico?|Que unidade indica massa de PM2,5 por volume de ar?|Como expressar a medida da concentração de partículas finas?|Em que unidade podemos informar a quantidade de PM2,5 por metro cúbico de ar?

A temperatura determina a poluição?|A temperatura sozinha explica a poluição?|A concentração depende exclusivamente da temperatura?|Somente a temperatura define a qualidade do ar?|Temperatura é suficiente para determinar a concentração?|A poluição possui outros fatores além da temperatura?|As emissões também afetam a concentração?|Temperatura e outros fatores da poluição.|A concentração de poluentes depende de mais de uma variável?|É suficiente conhecer a temperatura para determinar a concentração dos poluentes?

Por que monitorar a qualidade do ar?|Explique a importância de medir os poluentes.|Por que acompanhar as concentrações atmosféricas?|Monitoramento da qualidade do ar: finalidade.|Para que monitoramos o material particulado?|O que o monitoramento permite observar?|Qual é a utilidade de medir a concentração dos poluentes?|Por que acompanhar as mudanças na concentração?|O que podemos conhecer por meio do monitoramento ambiental?|Qual é o benefício de acompanhar continuamente as concentrações no ar?

A poluição pode afetar a saúde?|A poluição atmosférica pode causar problemas de saúde?|Explique os riscos da exposição aos poluentes.|Poluentes atmosféricos e saúde humana.|Respirar ar poluído pode prejudicar a saúde?|A qualidade do ar influencia a saúde?|A exposição a partículas atmosféricas pode ser prejudicial?|Existem efeitos adversos da poluição sobre a saúde?|Como a exposição aos poluentes pode afetar as pessoas?|Existe relação entre a exposição aos poluentes do ar e efeitos adversos à saúde?

O que é um cenário sintético?|Defina cenário sintético.|Explique o significado de dados sintéticos em uma simulação.|Cenário sintético: definição.|Um cenário gerado por modelo é uma medição real?|O que caracteriza uma representação sintética?|Como distinguir um cenário sintético de uma observação real?|Explique um cenário produzido artificialmente.|O que significa um cenário produzido por um modelo?|Uma simulação sintética corresponde necessariamente a uma observação do ambiente real?

A AERIS prevê o futuro?|A AERIS faz previsões meteorológicas reais?|O simulador AERIS realiza previsão do tempo?|AERIS: simulação ou previsão meteorológica?|Os resultados da AERIS são previsões do tempo?|A AERIS funciona como serviço meteorológico?|Os cenários gerados são prognósticos meteorológicos?|A AERIS prevê condições meteorológicas futuras?|O simulador ambiental é um modelo de previsão meteorológica?|Posso interpretar os cenários condicionados da AERIS como previsões do tempo?

O que é um sensor ambiental?|Defina sensor ambiental.|Explique o que faz um sensor ambiental.|Sensor ambiental: definição.|Qual é a utilidade de um sensor no ambiente?|Que dispositivo mede variáveis ambientais?|O que um instrumento sensor ambiental mede?|Descreva um dispositivo de medição ambiental.|Explique a finalidade dos sensores ambientais.|Como se chama um dispositivo usado para medir variáveis do ambiente?

O que é um pico de concentração?|Defina pico de concentração.|Explique um valor elevado de concentração.|Pico de concentração: definição.|O que caracteriza um pico na série temporal?|O que significa um pico em um gráfico de concentração?|Descreva um pico de material particulado.|O que indica uma concentração muito elevada em um intervalo?|Como identificar conceitualmente um pico de concentração?|O que representa um valor elevado de concentração durante um período?

O que é monóxido de carbono?|Defina monóxido de carbono.|Explique o gás CO.|Monóxido de carbono: definição.|O CO pode surgir da combustão incompleta?|Como ocorre a formação do monóxido de carbono?|Que gás pode ser produzido pela combustão incompleta?|Qual processo pode gerar monóxido de carbono?|Explique a origem do monóxido de carbono.|Qual relação existe entre o monóxido de carbono e a combustão incompleta?

O que é um token?|Defina token na AERIS.|O que são tokens no Transformer?|Tokenização: unidade do texto.|O que representa um token de entrada?|Um token pode representar um caractere?|Como o texto é dividido em tokens na AERIS?|O que são os tokens do modelo híbrido?|Como o Transformer representa as unidades do texto?|Qual é a diferença entre os tokens do modelo por caracteres e do modelo híbrido?

O que é um embedding?|Defina embedding.|Explique uma representação vetorial aprendida.|Embedding: definição.|O que é um vetor de embedding?|Qual representação a rede aprende para os tokens?|Como representar um token por um vetor aprendido?|O que significa representação vetorial de tokens?|Explique o conceito de embedding.|Como se chama a representação vetorial que a rede neural aprende para um token?

Como o Transformer aprende?|Explique o treinamento do Transformer.|Como a rede ajusta seus pesos?|Como o modelo aprende a reduzir a loss?|Aprendizagem do Transformer.|O que acontece com os parâmetros durante o treinamento?|Como a rede melhora suas previsões?|O que significa aprender na rede neural?|Como são ajustados os parâmetros do Transformer?|O que a rede modifica para diminuir o erro das suas previsões?

O que é atenção causal?|Defina atenção causal.|Por que a atenção causal bloqueia o futuro?|Explique a máscara causal.|Atenção causal: finalidade.|O modelo pode acessar tokens futuros durante a previsão?|Como impedir acesso a posições futuras?|Qual o objetivo da máscara de atenção causal?|Explique o bloqueio das posições futuras.|Por que um token não pode consultar posições futuras na atenção causal?

Como o modelo gera texto?|Explique a geração autorregressiva.|Como a rede prevê o próximo token?|Como funciona a produção sequencial de texto?|Geração autorregressiva: funcionamento.|Como a AERIS continua o texto após uma previsão?|Como o modelo usa os tokens que acabou de gerar?|Como ocorre a previsão sequencial de tokens?|Explique a produção de texto pelo Decoder.|Como a sequência gerada é utilizada para produzir o próximo token?

O que é a função de perda?|Defina função de perda.|Explique o significado da loss.|Loss: definição.|Como quantificar o erro das previsões?|O que indica o valor da loss?|Qual função mede o erro do modelo?|Explique a medida de erro durante o treinamento.|O que significa a perda das previsões?|Qual é a finalidade da função que quantifica os erros produzidos pela rede?
"""

def normalizar(pergunta):

    texto = unicodedata.normalize(
        "NFC", pergunta
    ).casefold()

    return re.sub(
        r"[\W_]+", " ", texto
    ).strip()

linhas = [
    l.strip()
    for l in ampliacao.splitlines()
    if l.strip()
]

assert len(linhas) == 24

perguntas_vistas = {
    normalizar(r["pergunta"])
    for r in treino + validacao
}

teste = []

conceitos = {}

for numero, (original, linha) in enumerate(
    zip(originais, linhas), start=1
):

    partes = linha.split("|")

    assert len(partes) == 10

    original_esperada = partes[0]

    assert normalizar(original_esperada) == (
        normalizar(original["pergunta"])
    )

    grupo = original["grupo_semantico"]

    conceito = f"<CONCEITO_{numero:02d}>"

    resposta = original["resposta"]

    # Ajustes conceituais para contemplar
    # as duas formas de tokenizacao.

    if numero == 19:

        resposta = (
            "No modelo por caracteres, cada token "
            "representa um caractere. No modelo "
            "hibrido, pode representar uma palavra "
            "frequente ou um caractere."
        ).replace("hibrido", "híbrido")

    if numero == 23:

        resposta = (
            "O modelo prevê um token e utiliza "
            "a sequência resultante para continuar "
            "a geração de texto."
        )

    conceitos[grupo] = {
        "token": conceito,
        "pergunta_original": original["pergunta"],
        "resposta": resposta
    }

    for i, pergunta in enumerate(partes[1:], start=1):

        chave = normalizar(pergunta)

        if chave in perguntas_vistas:

            raise RuntimeError(
                "Pergunta duplicada: " + pergunta
            )

        perguntas_vistas.add(chave)

        conjunto = (
            "teste" if i == 9 else "treino"
        )

        registro = {
            "id": f"{grupo}_V03_{i}",
            "grupo_semantico": grupo,
            "pergunta": pergunta,
            "resposta": resposta,
            "conceito": conceito,
            "conjunto": conjunto,
            "origem": "ampliacao_sintetica_v03"
        }

        if conjunto == "teste":
            teste.append(registro)
        else:
            treino.append(registro)

# Uniformiza os metadados e as respostas
# em todos os conjuntos.

for conjunto, registros in [
    ("treino", treino),
    ("validacao", validacao),
    ("teste", teste)
]:

    for item in registros:

        info = conceitos[
            item["grupo_semantico"]
        ]

        item["conceito"] = info["token"]
        item["resposta"] = info["resposta"]
        item["conjunto"] = conjunto

        item["texto"] = (
            f"Pergunta: {item['pergunta']}\n"
            f"Resposta: {item['resposta']}"
        )

        item["sha256_texto"] = hashlib.sha256(
            item["texto"].encode("utf-8")
        ).hexdigest()

assert len(treino) == 288
assert len(validacao) == 24
assert len(teste) == 24

# Verifica a separacao das perguntas.

conjuntos = [
    {
        normalizar(r["pergunta"])
        for r in dados
    }
    for dados in [treino, validacao, teste]
]

assert not conjuntos[0] & conjuntos[1]
assert not conjuntos[0] & conjuntos[2]
assert not conjuntos[1] & conjuntos[2]

manifesto = {
    "projeto": "AERIS",
    "versao": "03_conceitual",
    "origem": "versao_02_instrucional",
    "conceitos": 24,
    "natureza": "dados_instrucionais_sinteticos",
    "respostas_atualizadas": [19, 23],
    "limitacoes": [
        "Conceitos compartilhados entre conjuntos.",
        "Teste de reformulacao, nao de conhecimento novo.",
        "Respostas canonicas compartilhadas.",
        "Dados sinteticos requerem revisao semantica."
    ],
    "hashes_origem": manifesto_base["conjuntos"],
    "conjuntos": {}
}

for nome, dados in [
    ("treino", treino),
    ("validacao", validacao),
    ("teste", teste)
]:

    bruto = "".join(
        json.dumps(
            r, ensure_ascii=False
        ) + "\n"
        for r in dados
    ).encode("utf-8")

    (DESTINO / f"{nome}.jsonl").write_bytes(
        bruto
    )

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

print("\n--- CORPUS V03 ---")
print("Conceitos:", len(conceitos))
print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Teste reservado:", len(teste))
print("Total:", len(treino + validacao + teste))
print("Sobreposicao de perguntas: ZERO")
print("Diretorio:", DESTINO)
