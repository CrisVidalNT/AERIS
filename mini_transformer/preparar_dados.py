
from pathlib import Path
import json
import torch
from torch.utils.data import Dataset, DataLoader

PASTA = Path(__file__).resolve().parent

# Carregar o vocabulário já criado
dados_vocab = json.loads(
    (PASTA / "vocabulario.json").read_text(encoding="utf-8")
)

caracteres = dados_vocab["caracteres"]

char_para_id = {
    char: i for i, char in enumerate(caracteres)
}

# Carregar as frases
texto = (PASTA / "corpus_ambiental.txt").read_text(
    encoding="utf-8-sig"
)

frases = [
    linha.strip()
    for linha in texto.splitlines()
    if linha.strip()
]

# Separação treino / validação
frases_treino = frases[:24]
frases_validacao = frases[24:]


def transformar_em_tokens(frases):
    texto = "\n".join(frases) + "\n"

    return torch.tensor(
        [char_para_id[c] for c in texto],
        dtype=torch.long
    )


tokens_treino = transformar_em_tokens(frases_treino)
tokens_validacao = transformar_em_tokens(frases_validacao)


class DatasetTexto(Dataset):

    def __init__(self, tokens, contexto=32):
        self.tokens = tokens
        self.contexto = contexto

        if len(tokens) <= contexto:
            raise ValueError("Texto insuficiente para o contexto.")

    def __len__(self):
        return len(self.tokens) - self.contexto

    def __getitem__(self, indice):

        trecho = self.tokens[
            indice:indice + self.contexto + 1
        ]

        x = trecho[:-1]
        y = trecho[1:]

        return x, y


# Configurações
contexto = 32
batch_size = 16

dataset_treino = DatasetTexto(
    tokens_treino, contexto
)

dataset_validacao = DatasetTexto(
    tokens_validacao, contexto
)

loader_treino = DataLoader(
    dataset_treino,
    batch_size=batch_size,
    shuffle=True
)

loader_validacao = DataLoader(
    dataset_validacao,
    batch_size=batch_size,
    shuffle=False
)


if __name__ == "__main__":

    print("\n--- DADOS DE TREINAMENTO AERIS 2.0 ---")

    print("Frases de treino:", len(frases_treino))
    print("Frases de validação:", len(frases_validacao))

    print("Tokens de treino:", len(tokens_treino))
    print("Tokens de validação:", len(tokens_validacao))

    print("Sequências de treino:", len(dataset_treino))
    print("Sequências de validação:", len(dataset_validacao))

    x, y = next(iter(loader_treino))

    print("\nFormato de X:", x.shape)
    print("Formato de Y:", y.shape)

    # Verificar se os alvos estão deslocados corretamente
    exemplo_x, exemplo_y = dataset_treino[0]

    teste = torch.equal(
        exemplo_x[1:],
        exemplo_y[:-1]
    )

    print("\nDeslocamento correto:", teste)
    print("Vocabulário:", len(caracteres))
