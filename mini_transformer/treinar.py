
from pathlib import Path
import torch

from modelo_linguagem import MiniTransformer
from preparar_dados import (
    loader_treino,
    loader_validacao,
    caracteres
)

# Reprodutibilidade
torch.manual_seed(42)

PASTA = Path(__file__).resolve().parent
CAMINHO_MODELO = PASTA / "modelo_transformer.pt"

# Configuracoes
config = {
    "vocab_size": len(caracteres),
    "d_model": 16,
    "num_heads": 2,
    "num_camadas": 2,
    "contexto": 32
}

epocas = 10
taxa_aprendizado = 0.001
paciencia = 3

# Criar o modelo
modelo = MiniTransformer(**config)

# Otimizador
otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=taxa_aprendizado
)


# Avaliacao sem atualizar os pesos
@torch.no_grad()
def avaliar(modelo, loader):

    modelo.eval()

    perda_total = 0
    total_tokens = 0

    for x, y in loader:

        _, perda = modelo(x, y)

        n = y.numel()

        perda_total += perda.item() * n
        total_tokens += n

    return perda_total / total_tokens


# Treinamento
melhor_validacao = float("inf")
epocas_sem_melhora = 0

print("\n--- TREINAMENTO AERIS 2.0 ---")

for epoca in range(1, epocas + 1):

    modelo.train()

    perda_total = 0
    total_tokens = 0

    for x, y in loader_treino:

        # Zerar gradientes anteriores
        otimizador.zero_grad()

        # Forward
        logits, perda = modelo(x, y)

        # Backpropagation
        perda.backward()

        # Controlar gradientes muito altos
        torch.nn.utils.clip_grad_norm_(
            modelo.parameters(), 1.0
        )

        # Atualizar pesos
        otimizador.step()

        n = y.numel()
        perda_total += perda.item() * n
        total_tokens += n

    perda_treino = perda_total / total_tokens

    # Avaliar no conjunto de validacao
    perda_val = avaliar(
        modelo, loader_validacao
    )

    print(
        f"Epoca {epoca:02d} | "
        f"Treino: {perda_treino:.4f} | "
        f"Validacao: {perda_val:.4f}"
    )

    # Guardar o melhor modelo
    if perda_val < melhor_validacao:

        melhor_validacao = perda_val
        epocas_sem_melhora = 0

        torch.save(
            {
                "modelo": modelo.state_dict(),
                "configuracao": config,
                "vocabulario": caracteres,
                "epoca": epoca,
                "perda_validacao": perda_val
            },
            CAMINHO_MODELO
        )

        print("  Melhor modelo salvo!")

    else:

        epocas_sem_melhora += 1

    # Early stopping
    if epocas_sem_melhora >= paciencia:

        print("\nEarly stopping acionado.")
        break


print("\n--- TREINAMENTO FINALIZADO ---")

print("Melhor perda de validacao:",
      round(melhor_validacao, 4))

print("Modelo salvo em:", CAMINHO_MODELO)
