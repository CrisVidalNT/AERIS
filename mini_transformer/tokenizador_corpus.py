
from pathlib import Path
import json
import torch

# Caminho da pasta do Mini Transformer
PASTA = Path(__file__).resolve().parent

# Ler o corpus em UTF-8
caminho = PASTA / "corpus_ambiental.txt"

texto = caminho.read_text(encoding="utf-8-sig")

# Remover linhas vazias
frases = [
    linha.strip()
    for linha in texto.splitlines()
    if linha.strip()
]

# Formar o texto completo
corpus = "\n".join(frases) + "\n"

# Criar vocabulário
caracteres = sorted(set(corpus))

char_para_id = {
    char: i for i, char in enumerate(caracteres)
}

id_para_char = {
    i: char for char, i in char_para_id.items()
}

# Converter texto em tokens
def codificar(texto):
    return [char_para_id[c] for c in texto]

# Reconstruir texto
def decodificar(tokens):
    return "".join(id_para_char[i] for i in tokens)


if __name__ == "__main__":

    # Transformar corpus em tensor
    ids = codificar(corpus)

    tokens = torch.tensor(
        ids,
        dtype=torch.long
    )

    # Salvar vocabulário
    with open(
        PASTA / "vocabulario.json",
        "w",
        encoding="utf-8"
    ) as arquivo:
        json.dump(
            {"caracteres": caracteres},
            arquivo,
            ensure_ascii=False,
            indent=2
        )

    print("\n--- TOKENIZADOR AERIS 2.0 ---")

    print("Total de frases:", len(frases))
    print("Total de tokens:", len(tokens))
    print("Tamanho do vocabulário:", len(caracteres))

    print("\nPrimeiros 20 tokens:")
    print(tokens[:20])

    print("\nPrimeira frase:")
    print(ascii(frases[0]))

    print("\nReconstrução correta:",
          decodificar(ids) == corpus)

    print("Caractere é reconhecido:",
          "é" in char_para_id)

    print("\nVocabulário salvo em vocabulario.json")
