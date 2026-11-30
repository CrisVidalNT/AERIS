
from pathlib import Path
import torch

from modelo_linguagem import MiniTransformer

# Localizar o modelo treinado
PASTA = Path(__file__).resolve().parent
CAMINHO_MODELO = PASTA / "modelo_transformer.pt"

torch.manual_seed(42)

# Carregar os pesos e as configuracoes
checkpoint = torch.load(
    CAMINHO_MODELO,
    map_location="cpu",
    weights_only=True
)

# Recuperar o vocabulario do treinamento
caracteres = checkpoint["vocabulario"]

char_para_id = {
    char: i for i, char in enumerate(caracteres)
}

id_para_char = {
    i: char for i, char in enumerate(caracteres)
}

# Reconstruir o modelo
modelo = MiniTransformer(
    **checkpoint["configuracao"]
)

modelo.load_state_dict(checkpoint["modelo"])
modelo.eval()


@torch.no_grad()
def gerar_texto(
    inicio,
    quantidade=120,
    temperatura=0.8,
    top_k=8
):

    # Validar o texto inicial
    desconhecidos = [
        c for c in inicio
        if c not in char_para_id
    ]

    if desconhecidos:
        raise ValueError(
            f"Caracteres desconhecidos: {desconhecidos}"
        )

    if temperatura <= 0:
        raise ValueError(
            "A temperatura deve ser positiva."
        )

    # Transformar texto em tokens
    tokens = [
        char_para_id[c] for c in inicio
    ]

    for _ in range(quantidade):

        # Respeitar o contexto de 32 tokens
        contexto = tokens[-modelo.contexto:]

        entrada = torch.tensor(
            [contexto],
            dtype=torch.long
        )

        # Executar a rede
        logits, _ = modelo(entrada)

        # Usar a ultima posicao
        logits = logits[0, -1, :]

        # Ajustar a temperatura da amostragem
        logits = logits / temperatura

        # Manter apenas os top-k candidatos
        if top_k is not None:
            k = min(top_k, len(caracteres))

            valores, indices = torch.topk(
                logits, k
            )

            filtrados = torch.full_like(
                logits, float("-inf")
            )

            filtrados[indices] = valores
            logits = filtrados

        # Converter em probabilidades
        probabilidades = torch.softmax(
            logits, dim=-1
        )

        # Sortear o proximo caractere
        proximo = torch.multinomial(
            probabilidades, num_samples=1
        ).item()

        tokens.append(proximo)

    return "".join(
        id_para_char[i] for i in tokens
    )


# -------- TESTE --------

if __name__ == "__main__":

    print("\n--- GERACAO AERIS 2.0 ---")

    print(
        "Modelo carregado da epoca:",
        checkpoint["epoca"]
    )

    print(
        "Perda de validacao:",
        checkpoint["perda_validacao"]
    )

    inicio = "A AERIS "

    resultado = gerar_texto(
        inicio=inicio,
        quantidade=120,
        temperatura=0.8,
        top_k=8
    )

    print("\nTexto inicial:", repr(inicio))
    print("\nTexto gerado:\n")
    print(resultado)
