from pathlib import Path
from datetime import datetime

import json
import hashlib
import os
import sys

import mlflow
import torch

from torch.nn.utils.rnn import pad_sequence
from modelo import ModeloLinguagem
from tokenizador import carregar_gold, obter_batch

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

GOLD = RAIZ / "data/linguagem/gold"

ORIGEM = (
    RAIZ / "models/linguagem"
    / "experimento_20261208_112707_735588"
    / "melhor.pt"
)

PASSOS = 2400
LR = 0.0005
BATCH = 8
LARGURA_PROMPT = 96
SEMENTE = 42

torch.manual_seed(SEMENTE)
torch.set_num_threads(4)

rng = torch.Generator()
rng.manual_seed(SEMENTE)

ckpt = torch.load(
    ORIGEM,
    map_location="cpu",
    weights_only=True
)

config = ckpt["configuracao"]
vocabulario = ckpt["vocabulario"]

stoi = {
    c: i for i, c in enumerate(vocabulario)
}

modelo = ModeloLinguagem(**config)
modelo.load_state_dict(ckpt["modelo"])

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LR,
    weight_decay=0.01
)

# ======================================
# 1. CARREGAMENTO DOS DADOS
# ======================================

textos, manifesto_base = carregar_gold(
    GOLD / "versao_01"
)

assert ckpt["sha256_treino"] == (
    manifesto_base["conjuntos"]["treino"]["sha256"]
)

dados_lm = torch.tensor(
    [stoi[c] for c in textos["treino"]],
    dtype=torch.long
)

pasta = GOLD / "versao_02_instrucional"

manifesto = json.loads(
    (pasta / "manifesto.json").read_text(
        encoding="utf-8-sig"
    )
)

def ler_registros(nome):

    bruto = (
        pasta / f"{nome}.jsonl"
    ).read_bytes()

    assert hashlib.sha256(bruto).hexdigest() == (
        manifesto["conjuntos"][nome]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]

treino = ler_registros("treino")
validacao = ler_registros("validacao")

assert len(treino) == 96
assert len(validacao) == 24

assert not (
    {r["pergunta"].casefold() for r in treino}
    &
    {r["pergunta"].casefold() for r in validacao}
)

# ======================================
# 2. ALINHAMENTO POSICIONAL
# ======================================

def montar_prompt(pergunta):

    texto = (
        f"Pergunta: {pergunta}\nResposta: "
    )

    if len(texto) > LARGURA_PROMPT:
        raise ValueError("Pergunta longa demais")

    # Padding com espacos a esquerda.
    # A resposta sempre comeca na mesma posicao.

    return texto.rjust(LARGURA_PROMPT)

def codificar(texto):

    return [
        stoi.get(c, 0)
        for c in texto
    ]

def preparar(registros):

    exemplos = []

    for item in registros:

        prefixo = montar_prompt(
            item["pergunta"]
        )

        resposta = item["resposta"] + "\n"

        ids = codificar(prefixo + resposta)

        assert 0 not in ids
        assert len(ids) - 1 <= config["contexto"]

        tokens = torch.tensor(
            ids, dtype=torch.long
        )

        X = tokens[:-1]
        Y = tokens[1:].clone()

        # Calcula a loss somente na resposta.

        Y[:len(prefixo) - 1] = -100

        exemplos.append((X, Y))

    return exemplos

dados_treino = preparar(treino)
dados_val = preparar(validacao)

def montar_batch(exemplos, indices):

    X = pad_sequence(
        [exemplos[i][0] for i in indices],
        batch_first=True,
        padding_value=0
    )

    Y = pad_sequence(
        [exemplos[i][1] for i in indices],
        batch_first=True,
        padding_value=-100
    )

    return X, Y

# ======================================
# 3. GERACAO AUTORREGRESSIVA
# ======================================

@torch.no_grad()
def gerar_lote(perguntas):

    modelo.eval()

    tokens = torch.tensor(
        [
            codificar(montar_prompt(p))
            for p in perguntas
        ],
        dtype=torch.long
    )

    respostas = [
        [] for _ in perguntas
    ]

    encerradas = torch.zeros(
        len(perguntas),
        dtype=torch.bool
    )

    fim = stoi["\n"]

    limite = (
        config["contexto"] - LARGURA_PROMPT
    )

    for _ in range(limite):

        logits, _ = modelo(tokens)

        ultimo = logits[:, -1, :].clone()

        ultimo[:, 0] = float("-inf")

        proximo = ultimo.argmax(dim=-1)

        proximo[encerradas] = fim

        for i, token in enumerate(proximo.tolist()):

            if encerradas[i]:
                continue

            if token == fim:

                encerradas[i] = True

            else:

                respostas[i].append(
                    vocabulario[token]
                )

        if encerradas.all():
            break

        tokens = torch.cat(
            [tokens, proximo.unsqueeze(1)],
            dim=1
        )

    return [
        "".join(r).strip()
        for r in respostas
    ]

# ======================================
# 4. VALIDACAO
# ======================================

@torch.no_grad()
def avaliar(exemplos):

    modelo.eval()

    soma = 0.0
    total = 0
    acertos = 0

    for i in range(0, len(exemplos), BATCH):

        indices = list(range(
            i,
            min(i + BATCH, len(exemplos))
        ))

        X, Y = montar_batch(
            exemplos, indices
        )

        logits, loss = modelo(X, Y)

        mascara = Y != -100
        n = mascara.sum().item()

        soma += loss.item() * n
        total += n

        acertos += (
            (logits.argmax(dim=-1) == Y)
            & mascara
        ).sum().item()

    return soma / total, acertos / total

@torch.no_grad()
def avaliar_historica():

    modelo.eval()

    tokens = torch.tensor(
        codificar(textos["validacao"]),
        dtype=torch.long
    )

    soma = 0.0
    total = 0

    contexto = config["contexto"]

    for i in range(0, len(tokens) - 1, contexto):

        trecho = tokens[i:i + contexto + 1]

        X = trecho[:-1].unsqueeze(0)
        Y = trecho[1:].unsqueeze(0)

        _, loss = modelo(X, Y)

        soma += loss.item() * Y.numel()
        total += Y.numel()

    return soma / total

# ======================================
# 5. MLFLOW E CHECKPOINTS
# ======================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"alinhado_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Alinhamento_Instrucional"
)

historico = []

melhor_criterio = (
    -1, float("-inf")
)

melhor_passo = 0
melhores_respostas = []

print("\n--- AERIS: TREINAMENTO ALINHADO ---")
print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Posicao inicial da resposta:", LARGURA_PROMPT)
print("Passos maximos:", PASSOS)

with mlflow.start_run(
    run_name=f"alinhado_{identificador}"
) as run:

    mlflow.log_params({
        **config,
        "largura_prompt": LARGURA_PROMPT,
        "passos_maximos": PASSOS,
        "learning_rate": LR,
        "peso_instrucional": 0.95,
        "peso_linguagem": 0.05,
        "batch_size": BATCH,
        "semente": SEMENTE,
        "checkpoint_origem": str(ORIGEM),
        "sha256_checkpoint_origem": hashlib.sha256(
            ORIGEM.read_bytes()
        ).hexdigest(),
        "sha256_treino": manifesto[
            "conjuntos"
        ]["treino"]["sha256"],
        "sha256_validacao": manifesto[
            "conjuntos"
        ]["validacao"]["sha256"]
    })

    def validar(passo):

        global melhor_criterio
        global melhor_passo
        global melhores_respostas

        perda_treino, acc_treino = avaliar(
            dados_treino
        )

        perda_val, acc_val = avaliar(
            dados_val
        )

        perda_historica = avaliar_historica()

        resultados = []

        for i in range(0, len(validacao), BATCH):

            grupo = validacao[i:i + BATCH]

            geradas = gerar_lote([
                item["pergunta"]
                for item in grupo
            ])

            for item, gerada in zip(grupo, geradas):

                resultados.append({
                    "pergunta": item["pergunta"],
                    "esperada": item["resposta"],
                    "gerada": gerada,
                    "exata": (
                        gerada.strip()
                        == item["resposta"].strip()
                    )
                })

        exatas = sum(
            r["exata"]
            for r in resultados
        )

        metricas = {
            "loss_inst_treino": perda_treino,
            "loss_inst_validacao": perda_val,
            "acc_inst_treino": acc_treino,
            "acc_inst_validacao": acc_val,
            "loss_validacao_historica": perda_historica,
            "respostas_exatas": exatas,
            "taxa_respostas_exatas": (
                exatas / len(validacao)
            )
        }

        mlflow.log_metrics(
            metricas, step=passo
        )

        historico.append({
            "passo": passo,
            **metricas
        })

        print(
            f"\nPasso {passo}/{PASSOS}"
            f"\nLoss treino: {perda_treino:.4f}"
            f"\nLoss validacao: {perda_val:.4f}"
            f"\nAcc validacao: {acc_val:.2%}"
            f"\nLoss historica: {perda_historica:.4f}"
            f"\nRespostas exatas: {exatas}/24",
            flush=True
        )

        # Prioriza respostas completas corretas.
        # Utiliza a loss para desempatar.

        criterio = (exatas, -perda_val)

        if criterio > melhor_criterio:

            melhor_criterio = criterio
            melhor_passo = passo
            melhores_respostas = resultados

            temporario = saida / "melhor.pt.tmp"

            torch.save({
                "modelo": modelo.state_dict(),
                "configuracao": config,
                "vocabulario": vocabulario,
                "passo": passo,
                "largura_prompt": LARGURA_PROMPT,
                "tipo": "instrucional_alinhado",
                "loss_validacao": perda_historica,
                "loss_inst_validacao": perda_val,
                "respostas_exatas": exatas,
                "sha256_treino": ckpt["sha256_treino"]
            }, temporario)

            temporario.replace(
                saida / "melhor.pt"
            )

            (saida / "respostas_validacao.json").write_text(
                json.dumps(
                    resultados,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

            print("Melhor checkpoint salvo.")

        return exatas

    validar(0)

    # ==================================
    # 6. TREINAMENTO
    # ==================================

    for passo in range(1, PASSOS + 1):

        modelo.train()

        indices = torch.randint(
            0, len(dados_treino),
            (BATCH,),
            generator=rng
        ).tolist()

        X, Y = montar_batch(
            dados_treino, indices
        )

        X_lm, Y_lm = obter_batch(
            dados_lm,
            config["contexto"],
            4,
            rng
        )

        otimizador.zero_grad()

        _, loss_inst = modelo(X, Y)

        _, loss_lm = modelo(X_lm, Y_lm)

        loss = (
            0.95 * loss_inst
            + 0.05 * loss_lm
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Loss nao finita")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            1.0,
            error_if_nonfinite=True
        )

        otimizador.step()

        if passo % 50 == 0:

            mlflow.log_metrics({
                "loss_batch": loss.item(),
                "loss_batch_inst": loss_inst.item(),
                "loss_batch_lm": loss_lm.item()
            }, step=passo)

            print(
                f"Treinando: {passo}/{PASSOS}"
                f" | Loss: {loss.item():.4f}",
                flush=True
            )

        if passo % 200 == 0:

            exatas = validar(passo)

            if exatas == len(validacao):

                print(
                    "Todas as respostas de "
                    "validacao foram reproduzidas."
                )

                break

    # ==================================
    # 7. RESULTADOS
    # ==================================

    (saida / "historico.json").write_text(
        json.dumps(
            historico, indent=2
        ),
        encoding="utf-8"
    )

    mlflow.log_metrics({
        "melhor_passo": melhor_passo,
        "melhor_total_exatas": melhor_criterio[0]
    })

    mlflow.log_artifacts(str(saida))

print("\n--- MELHORES RESPOSTAS DE VALIDACAO ---")

for item in melhores_respostas:

    print("\nPergunta:", item["pergunta"])
    print("AERIS:", item["gerada"])
    print("Esperada:", item["esperada"])
    print("Exata:", item["exata"])

print("\n--- TREINAMENTO FINALIZADO ---")
print("Melhor passo:", melhor_passo)
print("Melhor total exatas:", melhor_criterio[0])
print("Checkpoint:", saida / "melhor.pt")
