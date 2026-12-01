
from pathlib import Path
import math
import torch
import torch.nn.functional as F

from modelo_linguagem import MiniTransformer

PASTA = Path(__file__).resolve().parent

# Checkpoints dos dois experimentos
caminhos = {
    "Experimento 1": (
        PASTA / "experimentos"
        / "baseline_30_frases"
        / "modelo_transformer.pt"
    ),
    "Experimento 2": (
        PASTA / "experimentos"
        / "corpus_ampliado"
        / "modelo_transformer_exp2.pt"
    )
}

# Mesmo conjunto de teste para ambos
texto = (PASTA / "corpus_teste.txt").read_text(
    encoding="utf-8-sig"
)

frases = [
    linha.strip()
    for linha in texto.splitlines()
    if linha.strip()
]


def avaliar_experimento(caminho):

    checkpoint = torch.load(
        caminho,
        map_location="cpu",
        weights_only=True
    )

    vocabulario = checkpoint["vocabulario"]

    char_para_id = {
        c: i for i, c in enumerate(vocabulario)
    }

    modelo = MiniTransformer(
        **checkpoint["configuracao"]
    )

    modelo.load_state_dict(checkpoint["modelo"])
    modelo.eval()

    contexto = checkpoint["configuracao"]["contexto"]

    perda_total = 0.0
    acertos = 0
    total = 0

    with torch.inference_mode():

        for frase in frases:

            ids = torch.tensor(
                [char_para_id[c] for c in frase],
                dtype=torch.long
            )

            x = ids[:-1]
            y = ids[1:]

            # Cada alvo e avaliado somente uma vez
            for inicio in range(0, len(x), contexto):

                entrada = x[inicio:inicio + contexto]
                alvo = y[inicio:inicio + contexto]

                logits, _ = modelo(
                    entrada.unsqueeze(0)
                )

                logits = logits[0]

                perda_total += F.cross_entropy(
                    logits,
                    alvo,
                    reduction="sum"
                ).item()

                acertos += (
                    logits.argmax(dim=-1) == alvo
                ).sum().item()

                total += alvo.numel()

    entropia = perda_total / total

    return {
        "entropia": entropia,
        "perplexidade": math.exp(entropia),
        "acuracia": 100 * acertos / total,
        "total": total
    }


print("\n--- COMPARACAO AERIS 2.0 ---")

resultados = {}

for nome, caminho in caminhos.items():

    resultados[nome] = avaliar_experimento(caminho)

    r = resultados[nome]

    print(f"\n{nome}")
    print("Caracteres avaliados:", r["total"])
    print("Entropia cruzada:", round(r["entropia"], 4))
    print("Perplexidade:", round(r["perplexidade"], 4))
    print("Acuracia:", round(r["acuracia"], 2), "%")


diferenca = (
    resultados["Experimento 1"]["entropia"]
    - resultados["Experimento 2"]["entropia"]
)

print("\nDiferenca de entropia:", round(diferenca, 4))
