
from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader

from preparar_dados import DatasetTexto

# Diretorio do Mini Transformer
PASTA = Path(__file__).resolve().parent

# Configuracoes iguais ao Experimento 1
contexto = 32
batch_size = 16

# Carregar o vocabulario original
dados_vocab = json.loads(
    (PASTA / "vocabulario.json").read_text(
        encoding="utf-8"
    )
)

caracteres = dados_vocab["caracteres"]

char_para_id = {
    char: i for i, char in enumerate(caracteres)
}

# Funcao para carregar frases
def carregar_frases(nome_arquivo):

    texto = (PASTA / nome_arquivo).read_text(
        encoding="utf-8-sig"
    )

    return [
        linha.strip()
        for linha in texto.splitlines()
        if linha.strip()
    ]


# Corpus original
frases_originais = carregar_frases(
    "corpus_ambiental.txt"
)

# Corpus adicional
frases_adicionais = carregar_frases(
    "corpus_adicional.txt"
)

# Preservar a divisao original
frases_treino = (
    frases_originais[:24]
    + frases_adicionais
)

frases_validacao = frases_originais[24:]

# Verificar separacao dos dados
assert len(frases_originais) == 30
assert len(frases_adicionais) == 28
assert len(frases_treino) == 52
assert len(frases_validacao) == 6

assert not (
    set(frases_treino)
    & set(frases_validacao)
), "Existem frases repetidas entre treino e validacao."

# Transformar textos em tokens
def transformar_em_tokens(frases):

    texto = "\n".join(frases) + "\n"

    desconhecidos = set(texto) - set(caracteres)

    if desconhecidos:
        raise ValueError(
            f"Caracteres desconhecidos: {desconhecidos}"
        )

    return torch.tensor(
        [char_para_id[c] for c in texto],
        dtype=torch.long
    )


tokens_treino = transformar_em_tokens(
    frases_treino
)

tokens_validacao = transformar_em_tokens(
    frases_validacao
)

# Criar os datasets
dataset_treino = DatasetTexto(
    tokens_treino,
    contexto=contexto
)

dataset_validacao = DatasetTexto(
    tokens_validacao,
    contexto=contexto
)

# Gerador para reprodutibilidade
gerador = torch.Generator().manual_seed(42)

# Criar DataLoaders
loader_treino = DataLoader(
    dataset_treino,
    batch_size=batch_size,
    shuffle=True,
    generator=gerador
)

loader_validacao = DataLoader(
    dataset_validacao,
    batch_size=batch_size,
    shuffle=False
)


if __name__ == "__main__":

    print("\n--- EXPERIMENTO 2: CORPUS AMPLIADO ---")

    print("Frases originais:", len(frases_originais))
    print("Frases adicionais:", len(frases_adicionais))

    print("\nFrases de treino:", len(frases_treino))
    print("Frases de validacao:", len(frases_validacao))

    print("\nTokens de treino:", len(tokens_treino))
    print("Tokens de validacao:", len(tokens_validacao))

    print("\nSequencias de treino:", len(dataset_treino))
    print("Sequencias de validacao:", len(dataset_validacao))

    print("\nVocabulário:", len(caracteres))

    x, y = next(iter(loader_treino))

    print("\nFormato X:", x.shape)
    print("Formato Y:", y.shape)

    print(
        "Deslocamento correto:",
        torch.equal(x[:, 1:], y[:, :-1])
    )

    print(
        "Treino e validacao separados:",
        not bool(
            set(frases_treino) & set(frases_validacao)
        )
    )
