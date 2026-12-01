
from pathlib import Path
import torch

from modelo_linguagem import MiniTransformer

PASTA = Path(__file__).resolve().parent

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


def carregar_modelo(caminho):

    checkpoint = torch.load(
        caminho,
        map_location="cpu",
        weights_only=True
    )

    modelo = MiniTransformer(
        **checkpoint["configuracao"]
    )

    modelo.load_state_dict(
        checkpoint["modelo"]
    )

    modelo.eval()

    return modelo, checkpoint["vocabulario"]


@torch.inference_mode()
def gerar(
    modelo,
    vocabulario,
    inicio="A AERIS ",
    quantidade=120,
    temperatura=0.8,
    top_k=8
):

    char_para_id = {
        c: i for i, c in enumerate(vocabulario)
    }

    id_para_char = {
        i: c for i, c in enumerate(vocabulario)
    }

    # Mesma semente para cada geracao
    gerador = torch.Generator().manual_seed(42)

    tokens = [char_para_id[c] for c in inicio]

    for _ in range(quantidade):

        contexto = tokens[-modelo.contexto:]

        entrada = torch.tensor(
            [contexto],
            dtype=torch.long
        )

        logits, _ = modelo(entrada)

        logits = logits[0, -1] / temperatura

        valores, indices = torch.topk(
            logits, min(top_k, len(vocabulario))
        )

        filtrados = torch.full_like(
            logits, float("-inf")
        )

        filtrados[indices] = valores

        probabilidades = torch.softmax(
            filtrados, dim=-1
        )

        proximo = torch.multinomial(
            probabilidades,
            num_samples=1,
            generator=gerador
        ).item()

        tokens.append(proximo)

    return "".join(
        id_para_char[i] for i in tokens
    )


print("\n--- COMPARACAO DE GERACAO AERIS 2.0 ---")

for nome, caminho in caminhos.items():

    modelo, vocabulario = carregar_modelo(caminho)

    texto = gerar(
        modelo,
        vocabulario,
        inicio="A AERIS ",
        quantidade=120,
        temperatura=0.8,
        top_k=8
    )

    print(f"\n--- {nome} ---")
    print(texto)
    print("-" * 50)
