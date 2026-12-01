
import json
from pathlib import Path

import torch

from modelo_chat import TransformerChat

PASTA = Path(__file__).resolve().parent

dados = json.loads(
    (PASTA / "dados_preparados.json").read_text(
        encoding="utf-8"
    )
)

checkpoint = torch.load(
    PASTA / "modelo_chat_treinado.pt",
    map_location="cpu",
    weights_only=True
)

modelo = TransformerChat(
    **checkpoint["configuracao"]
)

modelo.load_state_dict(checkpoint["modelo"])
modelo.eval()

vocabulario = checkpoint["vocabulario"]
rotulos = checkpoint["rotulos"]

char_para_id = {
    caractere: indice
    for indice, caractere in enumerate(vocabulario)
}

limite = checkpoint["configuracao"]["comprimento_maximo"]

acertos = 0

print("\n--- VALIDACAO DO CHAT AERIS ---")
print("Checkpoint da epoca:", checkpoint["epoca"])

for exemplo in dados["validacao"]:

    pergunta = exemplo["texto"]
    esperado = exemplo["intencao"]

    ids = [
        char_para_id.get(caractere, 1)
        for caractere in pergunta.lower().strip()[:limite]
    ]

    ids += [0] * (limite - len(ids))

    entrada = torch.tensor([ids], dtype=torch.long)

    with torch.inference_mode():
        logits = modelo(entrada)
        probabilidades = torch.softmax(logits, dim=1)

    indice = probabilidades.argmax(dim=1).item()
    previsto = rotulos[indice]

    correto = previsto == esperado
    acertos += int(correto)

    print("\nPergunta:", pergunta)
    print("Esperado:", esperado)
    print("Previsto:", previsto)
    print("Resultado:", "CERTO" if correto else "ERRO")

total = len(dados["validacao"])

print("\n--- RESULTADO FINAL ---")
print("Acertos:", acertos, "de", total)
print("Acuracia:", f"{100 * acertos / total:.1f}%")
