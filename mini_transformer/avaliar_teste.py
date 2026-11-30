
from pathlib import Path
import math
import torch
import torch.nn.functional as F

from modelo_linguagem import MiniTransformer
from preparar_dados import tokens_treino, caracteres

PASTA = Path(__file__).resolve().parent

# Carregar checkpoint original
checkpoint = torch.load(
    PASTA / "experimentos/baseline_30_frases/modelo_transformer.pt",
    map_location="cpu",
    weights_only=True
)

vocabulario = checkpoint["vocabulario"]
assert vocabulario == caracteres

char_para_id = {
    c: i for i, c in enumerate(vocabulario)
}

V = len(vocabulario)

# Reconstruir Transformer
modelo = MiniTransformer(
    **checkpoint["configuracao"]
)

modelo.load_state_dict(checkpoint["modelo"])
modelo.eval()

# Carregar frases de teste
texto = (PASTA / "corpus_teste.txt").read_text(
    encoding="utf-8-sig"
)

frases = [
    linha.strip()
    for linha in texto.splitlines()
    if linha.strip()
]

# Baseline 1: frequencia dos caracteres
frequencias = torch.bincount(
    tokens_treino,
    minlength=V
).float()

prob_simples = (
    (frequencias + 1) /
    (frequencias.sum() + V)
)

# Baseline 2: Bigram
pares = (
    tokens_treino[:-1] * V
    + tokens_treino[1:]
)

contagens = torch.bincount(
    pares,
    minlength=V * V
).reshape(V, V).float()

prob_bigram = (
    (contagens + 1) /
    (contagens.sum(dim=1, keepdim=True) + V)
)

# Acumuladores
perdas = {
    "Frequencia": 0.0,
    "Bigram": 0.0,
    "Transformer": 0.0
}

acertos = {
    "Frequencia": 0,
    "Bigram": 0,
    "Transformer": 0
}

total = 0
contexto = checkpoint["configuracao"]["contexto"]

with torch.inference_mode():

    for frase in frases:

        ids = torch.tensor(
            [char_para_id[c] for c in frase],
            dtype=torch.long
        )

        # Cada alvo aparece somente uma vez
        entradas = ids[:-1]
        alvos = ids[1:]

        for inicio in range(0, len(entradas), contexto):

            x = entradas[inicio:inicio + contexto]
            y = alvos[inicio:inicio + contexto]

            # Transformer
            logits, _ = modelo(x.unsqueeze(0))
            logits = logits[0]

            perdas["Transformer"] += F.cross_entropy(
                logits, y, reduction="sum"
            ).item()

            acertos["Transformer"] += (
                logits.argmax(dim=-1) == y
            ).sum().item()

            # Frequencia simples
            perdas["Frequencia"] += (
                -torch.log(prob_simples[y])
            ).sum().item()

            acertos["Frequencia"] += (
                prob_simples.argmax() == y
            ).sum().item()

            # Bigram
            probs = prob_bigram[x, y]

            perdas["Bigram"] += (
                -torch.log(probs)
            ).sum().item()

            acertos["Bigram"] += (
                prob_bigram[x].argmax(dim=-1) == y
            ).sum().item()

            total += y.numel()


print("\n--- TESTE INDEPENDENTE AERIS 2.0 ---")
print("Frases avaliadas:", len(frases))
print("Caracteres-alvo avaliados:", total)

for nome in ["Frequencia", "Bigram", "Transformer"]:

    entropia = perdas[nome] / total
    perplexidade = math.exp(entropia)
    acuracia = 100 * acertos[nome] / total

    print(f"\n{nome.upper()}")
    print("Entropia cruzada:", round(entropia, 4))
    print("Perplexidade:", round(perplexidade, 4))
    print("Acuracia:", round(acuracia, 2), "%")
