
import json
from pathlib import Path

import torch

from modelo_chat import TransformerChat

PASTA = Path(__file__).resolve().parent

dados = json.loads(
    (PASTA / "dados_preparados_exp2.json").read_text(
        encoding="utf-8"
    )
)

checkpoint = torch.load(
    PASTA / "experimento_2" / "modelo_chat_exp2.pt",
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
    c: i for i, c in enumerate(vocabulario)
}

limite = checkpoint["configuracao"]["comprimento_maximo"]


def classificar(pergunta):

    ids = [
        char_para_id.get(c, 1)
        for c in pergunta.lower().strip()[:limite]
    ]

    ids += [0] * (limite - len(ids))

    entrada = torch.tensor(
        [ids], dtype=torch.long
    )

    with torch.inference_mode():

        logits = modelo(entrada)

        probabilidades = torch.softmax(
            logits, dim=1
        )

        confianca, indice = probabilidades.max(dim=1)

    return (
        rotulos[indice.item()],
        confianca.item()
    )


print("\n--- AVALIACAO DO TRANSFORMER EXP2 ---")
print("Checkpoint da epoca:", checkpoint["epoca"])

acertos = 0

for exemplo in dados["validacao"]:

    pergunta = exemplo["texto"]
    esperado = exemplo["intencao"]

    previsto, confianca = classificar(pergunta)

    correto = previsto == esperado

    acertos += int(correto)

    print("\nPergunta:", pergunta)
    print("Esperado:", esperado)
    print("Previsto:", previsto)
    print(f"Confianca: {confianca:.1%}")
    print("Resultado:", "CERTO" if correto else "ERRO")
    print("-" * 45)

total = len(dados["validacao"])

print("\n--- RESULTADO FINAL ---")

print("Acertos:", acertos, "de", total)

print(f"Acuracia: {acertos / total:.1%}")
