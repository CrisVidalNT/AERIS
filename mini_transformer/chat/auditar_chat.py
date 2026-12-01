
import json
from pathlib import Path

from responder_chat import (
    responder,
    identificar_com_transformer
)

PASTA = Path(__file__).resolve().parent

dados = json.loads(
    (PASTA / "dados_preparados.json").read_text(
        encoding="utf-8"
    )
)

contagem = {}
acertos = 0

print("\n--- AUDITORIA DO CHAT AERIS ---")

for exemplo in dados["validacao"]:

    pergunta = exemplo["texto"]
    esperado = exemplo["intencao"]

    previsto, confianca = identificar_com_transformer(
        pergunta
    )

    resposta, metodo = responder(pergunta)

    acertos += int(previsto == esperado)

    contagem[metodo] = contagem.get(metodo, 0) + 1

    print("\nPergunta:", pergunta)
    print("Intencao esperada:", esperado)
    print("Intencao neural:", previsto)
    print(f"Confianca neural: {confianca:.1%}")
    print("Metodo utilizado:", metodo)
    print("Resposta:", resposta)
    print("-" * 50)

print("\n--- RESUMO DA AUDITORIA ---")

print("Acertos do Transformer:", acertos)
print("Total de perguntas:", len(dados["validacao"]))

for metodo, quantidade in contagem.items():
    print(f"{metodo}: {quantidade}")
