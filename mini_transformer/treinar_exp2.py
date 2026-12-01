
from pathlib import Path
import csv
import torch

from modelo_linguagem import MiniTransformer
from preparar_dados_exp2 import (
    loader_treino,
    loader_validacao,
    caracteres,
    tokens_treino
)

# Reprodutibilidade
SEMENTE = 42
torch.manual_seed(SEMENTE)

PASTA = Path(__file__).resolve().parent

# Pasta exclusiva do Experimento 2
PASTA_EXP = PASTA / "experimentos" / "corpus_ampliado"
PASTA_EXP.mkdir(parents=True, exist_ok=True)

CAMINHO_MODELO = PASTA_EXP / "modelo_transformer_exp2.pt"
CAMINHO_HISTORICO = PASTA_EXP / "historico_treino.csv"

# Mesma arquitetura do Experimento 1
config = {
    "vocab_size": len(caracteres),
    "d_model": 16,
    "num_heads": 2,
    "num_camadas": 2,
    "contexto": 32
}

# Mesmo orçamento de atualizacoes do experimento original
max_passos = 850
intervalo_validacao = 85
taxa_aprendizado = 0.001

# Inicializar um novo modelo do zero
modelo = MiniTransformer(**config)

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=taxa_aprendizado
)


@torch.no_grad()
def avaliar(modelo, loader):

    modelo.eval()

    perda_total = 0.0
    total_tokens = 0

    for x, y in loader:

        _, perda = modelo(x, y)

        n = y.numel()
        perda_total += perda.item() * n
        total_tokens += n

    return perda_total / total_tokens


# Variaveis de controle
melhor_validacao = float("inf")
melhor_passo = 0

historico = []
perdas_recentes = []

iterador = iter(loader_treino)

print("\n--- EXPERIMENTO 2: TREINAMENTO ---")
print("Tokens de treino:", len(tokens_treino))
print("Atualizacoes planejadas:", max_passos)

for passo in range(1, max_passos + 1):

    # Reiniciar o DataLoader quando terminar uma passagem
    try:
        x, y = next(iterador)

    except StopIteration:
        iterador = iter(loader_treino)
        x, y = next(iterador)

    modelo.train()

    # Zerar gradientes
    otimizador.zero_grad(set_to_none=True)

    # Forward
    _, perda = modelo(x, y)

    # Backpropagation
    perda.backward()

    # Estabilizar gradientes
    torch.nn.utils.clip_grad_norm_(
        modelo.parameters(),
        max_norm=1.0
    )

    # Atualizar os pesos
    otimizador.step()

    perdas_recentes.append(perda.item())

    # Validar a cada 85 atualizacoes
    if passo % intervalo_validacao == 0:

        perda_treino = (
            sum(perdas_recentes) / len(perdas_recentes)
        )

        perda_val = avaliar(
            modelo,
            loader_validacao
        )

        historico.append({
            "passo": passo,
            "perda_treino": perda_treino,
            "perda_validacao": perda_val
        })

        print(
            f"Passo {passo:03d} | "
            f"Treino: {perda_treino:.4f} | "
            f"Validacao: {perda_val:.4f}"
        )

        # Preservar o melhor checkpoint
        if perda_val < melhor_validacao:

            melhor_validacao = perda_val
            melhor_passo = passo

            torch.save(
                {
                    "modelo": modelo.state_dict(),
                    "configuracao": config,
                    "vocabulario": caracteres,
                    "passo": passo,
                    "perda_validacao": perda_val,
                    "semente": SEMENTE
                },
                CAMINHO_MODELO
            )

            print("  Melhor modelo salvo!")

        perdas_recentes = []


# Salvar historico das avaliacoes
with open(
    CAMINHO_HISTORICO,
    "w",
    newline="",
    encoding="utf-8"
) as arquivo:

    escritor = csv.DictWriter(
        arquivo,
        fieldnames=[
            "passo",
            "perda_treino",
            "perda_validacao"
        ]
    )

    escritor.writeheader()
    escritor.writerows(historico)


print("\n--- EXPERIMENTO 2 FINALIZADO ---")

print("Melhor passo:", melhor_passo)
print(
    "Melhor perda de validacao:",
    round(melhor_validacao, 4)
)

print("Modelo:", CAMINHO_MODELO)
print("Historico:", CAMINHO_HISTORICO)

print("\nReferencia do Experimento 1:")
print("Melhor perda de validacao: 2.5471")
