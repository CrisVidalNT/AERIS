
import json
import random
from pathlib import Path

PASTA = Path(__file__).resolve().parent

# Carregar perguntas e respostas
caminho = PASTA / "dados_intencoes.json"

dados = json.loads(
    caminho.read_text(encoding="utf-8-sig")
)

# Divisao reproduzivel
sorteio = random.Random(42)

conjuntos = {
    "treino": [],
    "validacao": [],
    "teste": []
}

for intencao in dados["intencoes"]:

    nome = intencao["nome"]
    perguntas = intencao["perguntas"].copy()

    assert len(perguntas) == 8

    sorteio.shuffle(perguntas)

    for pergunta in perguntas[:6]:
        conjuntos["treino"].append({
            "texto": pergunta,
            "intencao": nome
        })

    conjuntos["validacao"].append({
        "texto": perguntas[6],
        "intencao": nome
    })

    conjuntos["teste"].append({
        "texto": perguntas[7],
        "intencao": nome
    })

# Construir vocabulario apenas com textos de treino
texto_treino = "".join(
    exemplo["texto"].lower()
    for exemplo in conjuntos["treino"]
)

vocabulario = (
    ["<PAD>", "<UNK>"]
    + sorted(set(texto_treino))
)

rotulos = [
    item["nome"]
    for item in dados["intencoes"]
]

# Salvar a divisao para os proximos passos
resultado = {
    "semente": 42,
    "vocabulario": vocabulario,
    "rotulos": rotulos,
    **conjuntos
}

saida = PASTA / "dados_preparados.json"

saida.write_text(
    json.dumps(
        resultado,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n--- DADOS DO CHAT AERIS ---")
print("Treinamento:", len(conjuntos["treino"]))
print("Validacao:", len(conjuntos["validacao"]))
print("Teste:", len(conjuntos["teste"]))
print("Caracteres no vocabulario:", len(vocabulario))
print("Intencoes:", len(rotulos))
print("Arquivo salvo:", saida)
