
import json
from pathlib import Path

PASTA = Path(__file__).resolve().parent

dados = json.loads(
    (PASTA / "dados_preparados.json").read_text(
        encoding="utf-8"
    )
)

novos_exemplos = {
    "saudacao": [
        "Olá, como vai?",
        "Oi, assistente",
        "Olá, tudo certo?",
        "Bom dia, AERIS",
        "Boa tarde, assistente",
        "Boa noite, AERIS",
        "Prazer em conhecer você",
        "Oi, podemos conversar?",
        "Olá, você está aí?",
        "Saudações"
    ],

    "pm25": [
        "Defina PM2,5",
        "Qual o tamanho das partículas finas?",
        "O que são partículas suspensas?",
        "Me explique o material particulado fino",
        "Como podemos definir PM2,5?",
        "O que significa essa sigla PM2,5?",
        "Qual o significado de material particulado?",
        "Que tipo de partícula é o PM2,5?",
        "Quero entender o PM2,5",
        "Explique o conceito de partículas finas"
    ],

    "vento": [
        "Como ocorre a dispersão pelo vento?",
        "O ar em movimento transporta poluentes?",
        "Qual o efeito das correntes de ar?",
        "O vento espalha a poluição?",
        "A ausência de vento afeta a dispersão?",
        "Como o vento modifica a concentração?",
        "O vento forte dispersa partículas?",
        "Qual o papel do vento na atmosfera?",
        "A circulação do ar influencia os poluentes?",
        "Como funciona o transporte pelo vento?"
    ],

    "temperatura": [
        "Qual o efeito térmico sobre a poluição?",
        "Como o aquecimento influencia a atmosfera?",
        "O clima quente afeta os poluentes?",
        "Qual o papel da temperatura na atmosfera?",
        "Por que considerar as condições térmicas?",
        "Como o frio altera as condições atmosféricas?",
        "O aumento da temperatura afeta as partículas?",
        "A temperatura interfere na dispersão?",
        "Como as condições térmicas afetam o ar?",
        "O calor influencia a concentração de poluentes?"
    ],

    "simulacao": [
        "Quero iniciar uma simulação",
        "Como funciona a geração de cenários?",
        "Quais dados devo inserir?",
        "Gere um cenário ambiental",
        "Como produzir perfis horários?",
        "Gostaria de simular um dia",
        "Como executar o modelo ambiental?",
        "Quero criar três curvas",
        "Quais são as entradas do simulador?",
        "Como iniciar um experimento ambiental?"
    ],

    "comparacao": [
        "Quero verificar as diferenças entre curvas",
        "Compare os cenários ambientais",
        "Como avaliar duas condições diferentes?",
        "Quero analisar as curvas lado a lado",
        "Os cenários podem ser comparados?",
        "Como distinguir os resultados?",
        "Quero comparar os valores simulados",
        "Como avaliar diferenças entre perfis?",
        "Compare as condições ambientais",
        "Como analisar dois resultados diferentes?"
    ],

    "picos": [
        "O que significa concentração máxima?",
        "Como encontrar o máximo da curva?",
        "Explique os valores máximos",
        "Qual o significado de um pico?",
        "Como localizar o pico horário?",
        "O que representa o ponto mais alto?",
        "Como identificar a concentração máxima?",
        "O que significa o máximo do perfil?",
        "Explique o maior nível de concentração",
        "Como analisar os picos de poluição?"
    ],

    "limitacoes": [
        "As curvas representam medições reais?",
        "Existe incerteza nos resultados?",
        "O modelo pode cometer erros?",
        "A simulação representa uma certeza?",
        "Os cenários são valores garantidos?",
        "Qual o grau de confiabilidade do modelo?",
        "Os resultados são apenas estimativas?",
        "O modelo substitui uma estação de medição?",
        "A AERIS possui restrições?",
        "Qual a diferença entre simulação e realidade?"
    ],

    "despedida": [
        "Até a próxima",
        "Nos vemos depois",
        "Muito obrigado",
        "Obrigada pela ajuda",
        "Vou encerrar por aqui",
        "Foi bom conversar",
        "Até outro dia",
        "Agradeço pela explicação",
        "Tchau, AERIS",
        "Finalizar conversa"
    ]
}

# Evitar duplicacoes entre os conjuntos
existentes = {
    item["texto"].lower().strip()
    for conjunto in ["treino", "validacao", "teste"]
    for item in dados[conjunto]
}

adicionados = 0

for intencao, perguntas in novos_exemplos.items():

    for pergunta in perguntas:

        chave = pergunta.lower().strip()

        if chave in existentes:
            continue

        dados["treino"].append({
            "texto": pergunta,
            "intencao": intencao
        })

        existentes.add(chave)
        adicionados += 1

# Recriar o vocabulario apenas com dados de treino
texto_treino = "".join(
    item["texto"].lower()
    for item in dados["treino"]
)

dados["vocabulario"] = (
    ["<PAD>", "<UNK>"]
    + sorted(set(texto_treino))
)

# Salvar separadamente, preservando o experimento original
saida = PASTA / "dados_preparados_exp2.json"

saida.write_text(
    json.dumps(
        dados,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n--- CORPUS AMPLIADO DO CHAT ---")
print("Novos exemplos:", adicionados)
print("Treinamento:", len(dados["treino"]))
print("Validacao:", len(dados["validacao"]))
print("Teste:", len(dados["teste"]))
print("Vocabulario:", len(dados["vocabulario"]))
print("Intencoes:", len(dados["rotulos"]))
print("Arquivo salvo:", saida)
