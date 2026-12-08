from pathlib import Path

import hashlib
import json
import math
import sys

import torch

from modelo import ModeloLinguagem
from tokenizador import carregar_gold

sys.stdout.reconfigure(encoding="utf-8")

torch.manual_seed(42)
torch.set_num_threads(4)

torch.set_printoptions(
    precision=4,
    sci_mode=False,
    linewidth=120
)

RAIZ = Path(__file__).resolve().parents[1]

GOLD = RAIZ / "data/linguagem/gold/versao_01"

PRE_TREINO = (
    RAIZ / "models/linguagem"
    / "experimento_20261208_112707_735588"
    / "melhor.pt"
)

AJUSTE = (
    RAIZ / "models/linguagem/ajustes"
    / "instrucional_20261208_113635_418489"
    / "melhor.pt"
)

def carregar(caminho):

    checkpoint = torch.load(
        caminho,
        map_location="cpu",
        weights_only=True
    )

    modelo = ModeloLinguagem(
        **checkpoint["configuracao"]
    )

    modelo.load_state_dict(
        checkpoint["modelo"]
    )

    modelo.eval()

    return modelo, checkpoint


modelo, checkpoint = carregar(PRE_TREINO)

config = checkpoint["configuracao"]
vocabulario = checkpoint["vocabulario"]

stoi = {
    c: i for i, c
    in enumerate(vocabulario)
}

textos, manifesto = carregar_gold(GOLD)

assert checkpoint["sha256_treino"] == (
    manifesto["conjuntos"]["treino"]["sha256"]
)

def codificar(texto):

    return [stoi.get(c, 0) for c in texto]


# ==========================================
# ETAPA 1 - DADOS E TOKENIZACAO
# ==========================================

print("\n" + "=" * 65)
print("ETAPA 1 - DADOS E TOKENIZACAO")
print("=" * 65)

print("Caracteres de treino:", len(textos["treino"]))
print("Vocabulario:", len(vocabulario))
print("Parametros:", sum(
    p.numel() for p in modelo.parameters()
))

trecho = textos["treino"][:7]

ids = codificar(trecho)

print("\nTexto real do corpus:", repr(trecho))

print("\nCaractere -> ID")

for c in trecho:
    print(repr(c), "->", stoi[c])

print("\nSequencia de IDs:", ids)

# ==========================================
# ETAPA 2 - OBJETIVO DO TREINAMENTO
# ==========================================

print("\n" + "=" * 65)
print("ETAPA 2 - ENTRADAS E ALVOS")
print("=" * 65)

tokens = torch.tensor(
    [ids], dtype=torch.long
)

X = tokens[:, :-1]
Y = tokens[:, 1:]

print("X:", X)
print("Y:", Y)

print("\nEntrada -> Alvo")

for x, y in zip(X[0], Y[0]):

    print(
        repr(vocabulario[x.item()]),
        "->",
        repr(vocabulario[y.item()])
    )

with torch.no_grad():

    posicoes = torch.arange(X.size(1))

    E = modelo.embedding_tokens(X)
    P = modelo.embedding_posicoes(posicoes)

    representacao = E + P

    print("\nDimensao dos embeddings:", E.shape)
    print("Embedding do primeiro token:")
    print(E[0, 0])

    print("\nEmbedding da primeira posicao:")
    print(P[0])

    print("\nSoma token + posicao:")
    print(representacao[0, 0])


# ==========================================
# ETAPA 3 - MECANISMO DE ATENCAO
# ==========================================

print("\n" + "=" * 65)
print("ETAPA 3 - MECANISMO DE ATENCAO")
print("=" * 65)

with torch.no_grad():

    bloco = modelo.blocos[0]

    entrada_atencao = bloco.norm1(
        representacao
    )

    _, detalhes = bloco.atencao(
        entrada_atencao,
        inspecionar=True
    )

    Q = detalhes["Q"][0, 0]
    K = detalhes["K"][0, 0]
    V = detalhes["V"][0, 0]

    dk = Q.size(-1)

    print("\nPrimeiro bloco, primeira cabeca")

    print("Q:\n", Q)
    print("\nK:\n", K)
    print("\nV:\n", V)

    print("\nDimensao de Q:", Q.shape)
    print("Dimensao de K:", K.shape)
    print("Dimensao de V:", V.shape)
    print("dk:", dk)

    scores = Q @ K.T

    escalonados = scores / math.sqrt(dk)

    mascarados = escalonados.masked_fill(
        bloco.atencao.mascara[
            :X.size(1), :X.size(1)
        ],
        float("-inf")
    )

    pesos = torch.softmax(
        mascarados, dim=-1
    )

    contexto = pesos @ V

    print("\nQK transposto:\n", scores)

    print("\nScores escalonados:\n", escalonados)

    print("\nScores com mascara causal:\n", mascarados)

    print("\nPesos apos softmax:\n", pesos)

    print("\nSoma dos pesos por linha:")
    print(pesos.sum(dim=-1))

    print("\nRepresentacoes contextualizadas:")
    print(contexto)

    assert torch.allclose(
        pesos,
        detalhes["pesos"][0, 0],
        atol=1e-6
    )

    assert torch.allclose(
        contexto,
        detalhes["contexto_por_cabeca"][0, 0],
        atol=1e-6
    )

    assert torch.allclose(
        pesos.sum(dim=-1),
        torch.ones(X.size(1)),
        atol=1e-6
    )

    assert torch.count_nonzero(
        torch.triu(pesos, diagonal=1)
    ).item() == 0

    # Teste da causalidade na rede completa

    X_alterado = X.clone()

    X_alterado[0, -1] = (
        X_alterado[0, -1] + 1
    ) % len(vocabulario)

    logits_original, _ = modelo(X)

    logits_alterados, _ = modelo(X_alterado)

    assert torch.allclose(
        logits_original[:, :-1],
        logits_alterados[:, :-1],
        atol=1e-5,
        rtol=1e-5
    )

    print("\nSoftmax: OK")
    print("Mascara causal: OK")
    print("Calculo manual da atencao: OK")
    print("Causalidade na rede completa: OK")


# ==========================================
# ETAPA 4 - COMO O MODELO APRENDE
# ==========================================

print("\n" + "=" * 65)
print("ETAPA 4 - LOSS, GRADIENTES E ADAMW")
print("=" * 65)

with torch.no_grad():

    logits, loss = modelo(X, Y)

    print("\nDimensao dos logits:", logits.shape)

    print("\nLogits da primeira posicao:")
    print(logits[0, 0])

    probabilidades = torch.softmax(
        logits, dim=-1
    )

    probabilidades_alvo = (
        probabilidades.gather(
            -1, Y.unsqueeze(-1)
        ).squeeze(-1)
    )

    loss_manual = (
        -probabilidades_alvo.log().mean()
    )

    valores, indices = torch.topk(
        probabilidades[0, 0], k=5
    )

    print("\nCinco caracteres mais provaveis:")

    for prob, indice in zip(valores, indices):

        print(
            repr(vocabulario[indice.item()]),
            f"{prob.item():.4%}"
        )

    print("\nAlvo correto:", repr(
        vocabulario[Y[0, 0].item()]
    ))

    print("Probabilidade do alvo:",
          probabilidades_alvo[0, 0].item())

    print("Loss PyTorch:", loss.item())
    print("Loss manual:", loss_manual.item())

    assert torch.allclose(
        loss, loss_manual, atol=1e-6
    )

    print("Cross-Entropy manual: OK")


# Demonstracao de uma atualizacao real.
# Otimizador novo, sem modificar o checkpoint.

modelo.train()

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=0.0003,
    weight_decay=0.01
)

otimizador.zero_grad()

logits, loss = modelo(X, Y)

loss.backward()

parametro = modelo.camada_saida.weight

gradientes = parametro.grad

indice = gradientes.abs().argmax().item()

antes = parametro.detach().flatten()[
    indice
].item()

gradiente = gradientes.flatten()[
    indice
].item()

otimizador.step()

depois = parametro.detach().flatten()[
    indice
].item()

print("\nParametro selecionado: camada_saida.weight")
print("Indice:", indice)
print("Valor antes:", antes)
print("Gradiente:", gradiente)
print("Valor depois:", depois)
print("Variacao:", depois - antes)

assert antes != depois

print("Backpropagation: OK")
print("Atualizacao AdamW: OK")
print("Checkpoint original preservado.")


# ==========================================
# ETAPA 5 - TESTE EXPLORATORIO RESERVADO
# ==========================================

print("\n" + "=" * 65)
print("AVALIACAO NO CONJUNTO DE TESTE")
print("=" * 65)

bruto = (GOLD / "teste.txt").read_bytes()

assert hashlib.sha256(bruto).hexdigest() == (
    manifesto["conjuntos"]["teste"]["sha256"]
)

texto_teste = bruto.decode("utf-8")

dados_teste = torch.tensor(
    codificar(texto_teste),
    dtype=torch.long
)

print("Caracteres de teste:", len(dados_teste))
print("Tokens desconhecidos:",
      (dados_teste == 0).sum().item())


@torch.no_grad()
def avaliar(caminho):

    rede, ckpt = carregar(caminho)

    assert ckpt["vocabulario"] == vocabulario

    rede.eval()

    soma_loss = 0.0
    acertos = 0
    total = 0

    limite = ckpt["configuracao"]["contexto"]

    for i in range(
        0, len(dados_teste) - 1, limite
    ):

        trecho = dados_teste[i:i + limite + 1]

        x = trecho[:-1].unsqueeze(0)
        y = trecho[1:].unsqueeze(0)

        logits, loss = rede(x, y)

        soma_loss += loss.item() * y.numel()

        acertos += (
            logits.argmax(dim=-1) == y
        ).sum().item()

        total += y.numel()

    perda = soma_loss / total

    return {
        "loss": perda,
        "perplexidade": math.exp(perda),
        "acuracia": acertos / total,
        "alvos_avaliados": total
    }


for nome, caminho in [
    ("Pre-treinamento", PRE_TREINO),
    ("Fine-tuning", AJUSTE)
]:

    resultado = avaliar(caminho)

    print("\nModelo:", nome)

    for chave, valor in resultado.items():
        print(chave, ":", valor)

print("\nTODAS AS DEMONSTRACOES CONCLUIDAS.")
