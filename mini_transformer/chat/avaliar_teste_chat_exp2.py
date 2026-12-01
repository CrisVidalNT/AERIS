
import json
from pathlib import Path
from collections import Counter

from responder_chat import (
    identificar_com_transformer,
    responder,
    respostas,
    checkpoint
)

PASTA = Path(__file__).resolve().parent

dados = json.loads(
    (PASTA / "dados_preparados_exp2.json").read_text(
        encoding="utf-8"
    )
)

teste = dados["teste"]

acertos_neurais = 0
acertos_hibridos = 0
metodos = Counter()

print("\n--- AVALIACAO RESERVADA DE TESTE ---")
print("Checkpoint da epoca:", checkpoint["epoca"])

for exemplo in teste:

    pergunta = exemplo["texto"]
    esperado = exemplo["intencao"]

    previsto, confianca = (
        identificar_com_transformer(pergunta)
    )

    resposta, metodo = responder(pergunta)

    correto_neural = previsto == esperado

    correto_hibrido = resposta == respostas[esperado]

    acertos_neurais += int(correto_neural)
    acertos_hibridos += int(correto_hibrido)

    metodos[metodo] += 1

    print("\nPergunta:", pergunta)
    print("Intencao esperada:", esperado)
    print("Intencao neural:", previsto)
    print(f"Confianca neural: {confianca:.1%}")
    print("Metodo utilizado:", metodo)
    print("Acerto neural:", correto_neural)
    print("Acerto hibrido:", correto_hibrido)
    print("Resposta:", resposta)
    print("-" * 50)

total = len(teste)

print("\n--- RESULTADOS DO TESTE ---")

print("Total de perguntas:", total)

print("Acertos neurais:", acertos_neurais)
print(f"Acuracia neural: {acertos_neurais / total:.2%}")

print("Acertos hibridos:", acertos_hibridos)
print(f"Acuracia hibrida: {acertos_hibridos / total:.2%}")

print("\n--- METODOS UTILIZADOS ---")

for metodo, quantidade in metodos.items():
    print(f"{metodo}: {quantidade}")

