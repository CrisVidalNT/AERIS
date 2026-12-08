from pathlib import Path
from datetime import datetime

import hashlib
import json
import os
import sys
import time

import mlflow
import torch

from torch.nn.utils.rnn import pad_sequence
from modelo import ModeloLinguagem
from tokenizador import carregar_gold, obter_batch

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

GOLD = RAIZ / "data/linguagem/gold"

CHECKPOINT = (
    RAIZ / "models/linguagem"
    / "experimento_20261208_112707_735588"
    / "melhor.pt"
)

PASSOS = 1200
LR = 0.0002
SEMENTE = 42
BATCH_INST = 8
BATCH_LM = 4

PESO_INST = 0.8
PESO_LM = 0.2

PACIENCIA = 4

torch.manual_seed(SEMENTE)
torch.set_num_threads(4)

inicio = time.perf_counter()

# =====================================
# 1. MODELO DE ORIGEM
# =====================================

ckpt = torch.load(
    CHECKPOINT,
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

gerador = torch.Generator()
gerador.manual_seed(SEMENTE)

def codificar(texto):
    return [stoi.get(c, 0) for c in texto]


# =====================================
# 2. CORPUS ORIGINAL
# =====================================

textos, manifesto_original = carregar_gold(
    GOLD / "versao_01"
)

assert ckpt["sha256_treino"] == (
    manifesto_original["conjuntos"]["treino"]["sha256"]
)

dados_lm = torch.tensor(
    codificar(textos["treino"]),
    dtype=torch.long
)

validacao_lm = torch.tensor(
    codificar(textos["validacao"]),
    dtype=torch.long
)

# =====================================
# 3. CORPUS INSTRUCIONAL V02
# =====================================

pasta = GOLD / "versao_02_instrucional"

manifesto = json.loads(
    (pasta / "manifesto.json")
    .read_text(encoding="utf-8-sig")
)

def carregar_registros(conjunto):

    bruto = (
        pasta / f"{conjunto}.jsonl"
    ).read_bytes()

    assert hashlib.sha256(
        bruto
    ).hexdigest() == (
        manifesto["conjuntos"][conjunto]["sha256"]
    )

    return [
        json.loads(linha)
        for linha in bruto.decode("utf-8").splitlines()
        if linha.strip()
    ]


registros_treino = carregar_registros("treino")
registros_val = carregar_registros("validacao")

assert len(registros_treino) == 96
assert len(registros_val) == 24

assert not (
    {r["pergunta"].casefold() for r in registros_treino}
    &
    {r["pergunta"].casefold() for r in registros_val}
)

def preparar_exemplos(registros):

    exemplos = []
    desconhecidos = 0

    for item in registros:

        prefixo = (
            f"Pergunta: {item['pergunta']}"
            "\nResposta: "
        )

        resposta = item["resposta"] + "\n"

        assert 0 not in codificar(resposta)

        ids = codificar(prefixo + resposta)

        desconhecidos += ids.count(0)

        tokens = torch.tensor(
            ids, dtype=torch.long
        )

        assert len(tokens) - 1 <= config["contexto"]

        X = tokens[:-1]

        Y = tokens[1:].clone()

        # A pergunta fornece contexto.
        # A loss considera apenas a resposta.

        Y[:len(prefixo) - 1] = -100

        exemplos.append((X, Y))

    print("Tokens desconhecidos:", desconhecidos)

    return exemplos


print("\nPreparando treino instrucional:")
treino_inst = preparar_exemplos(registros_treino)

print("\nPreparando validacao instrucional:")
validacao_inst = preparar_exemplos(registros_val)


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


# =====================================
# 4. VALIDACAO
# =====================================

@torch.no_grad()
def avaliar_instrucional(exemplos):

    modelo.eval()

    soma = 0.0
    total = 0
    acertos = 0

    for i in range(0, len(exemplos), BATCH_INST):

        indices = list(range(
            i, min(i + BATCH_INST, len(exemplos))
        ))

        X, Y = montar_batch(exemplos, indices)

        logits, loss = modelo(X, Y)

        mascara = Y != -100

        n = mascara.sum().item()

        soma += loss.item() * n

        acertos += (
            (logits.argmax(dim=-1) == Y)
            & mascara
        ).sum().item()

        total += n

    return soma / total, acertos / total


@torch.no_grad()
def avaliar_linguagem():

    modelo.eval()

    soma = 0.0
    total = 0

    contexto = config["contexto"]

    for i in range(
        0, len(validacao_lm) - 1, contexto
    ):

        trecho = validacao_lm[
            i:i + contexto + 1
        ]

        X = trecho[:-1].unsqueeze(0)
        Y = trecho[1:].unsqueeze(0)

        _, loss = modelo(X, Y)

        soma += loss.item() * Y.numel()
        total += Y.numel()

    return soma / total


# =====================================
# 5. CHECKPOINTS E MLFLOW
# =====================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"misto_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Treinamento_Misto"
)

melhor_score = float("inf")
sem_melhoria = 0
historico = []

def salvar(nome, passo, metricas):

    temporario = saida / (nome + ".tmp")

    torch.save({
        "modelo": modelo.state_dict(),
        "otimizador": otimizador.state_dict(),
        "configuracao": config,
        "vocabulario": vocabulario,
        "passo": passo,
        "passos_pre_treinamento": ckpt["passo"],
        "sha256_treino": ckpt["sha256_treino"],
        "checkpoint_origem": str(CHECKPOINT),
        "tipo": "treinamento_misto",
        "loss_validacao": metricas["loss_val_historica"],
        **metricas
    }, temporario)

    temporario.replace(saida / nome)


def avaliar_tudo(passo):

    perda_treino, acc_treino = (
        avaliar_instrucional(treino_inst)
    )

    perda_val, acc_val = (
        avaliar_instrucional(validacao_inst)
    )

    perda_lm = avaliar_linguagem()

    score = (
        PESO_INST * perda_val
        + PESO_LM * perda_lm
    )

    metricas = {
        "loss_inst_treino": perda_treino,
        "acc_inst_treino": acc_treino,
        "loss_inst_validacao": perda_val,
        "acc_inst_validacao": acc_val,
        "loss_val_historica": perda_lm,
        "score_validacao_mista": score
    }

    mlflow.log_metrics(metricas, step=passo)

    historico.append({
        "passo": passo,
        **metricas
    })

    print(
        f"\nPasso {passo}/{PASSOS}"
        f"\nLoss inst treino: {perda_treino:.4f}"
        f"\nLoss inst validacao: {perda_val:.4f}"
        f"\nAcc inst treino: {acc_treino:.2%}"
        f"\nAcc inst validacao: {acc_val:.2%}"
        f"\nLoss historica: {perda_lm:.4f}"
        f"\nScore misto: {score:.4f}",
        flush=True
    )

    return metricas


print("\n--- AERIS: TREINAMENTO MISTO ---")
print("Treino instrucional:", len(treino_inst))
print("Validacao instrucional:", len(validacao_inst))
print("Checkpoint inicial:", CHECKPOINT)
print("Pasta de saida:", saida)

with mlflow.start_run(
    run_name=f"misto_{identificador}"
) as run:

    mlflow.log_params({
        **config,
        "checkpoint_origem": str(CHECKPOINT),
        "sha256_checkpoint_origem": hashlib.sha256(
            CHECKPOINT.read_bytes()
        ).hexdigest(),
        "passos_pre_treinamento": ckpt["passo"],
        "passos_maximos": PASSOS,
        "learning_rate": LR,
        "batch_instrucional": BATCH_INST,
        "batch_linguagem": BATCH_LM,
        "peso_instrucional": PESO_INST,
        "peso_linguagem": PESO_LM,
        "paciencia": PACIENCIA,
        "semente": SEMENTE,
        "corpus_original": "versao_01",
        "corpus_instrucional": "versao_02_instrucional",
        "sha256_instrucional_treino":
            manifesto["conjuntos"]["treino"]["sha256"],
        "sha256_instrucional_validacao":
            manifesto["conjuntos"]["validacao"]["sha256"]
    })

    print("MLflow Run ID:", run.info.run_id)

    metricas = avaliar_tudo(0)

    melhor_score = metricas[
        "score_validacao_mista"
    ]

    salvar("melhor.pt", 0, metricas)

    # =================================
    # 6. TREINAMENTO MISTO
    # =================================

    for passo in range(1, PASSOS + 1):

        modelo.train()

        indices = torch.randint(
            0,
            len(treino_inst),
            (BATCH_INST,),
            generator=gerador
        ).tolist()

        X_inst, Y_inst = montar_batch(
            treino_inst, indices
        )

        X_lm, Y_lm = obter_batch(
            dados_lm,
            config["contexto"],
            BATCH_LM,
            gerador
        )

        otimizador.zero_grad()

        # Forward instrucional
        _, loss_inst = modelo(X_inst, Y_inst)

        # Forward do corpus original
        _, loss_lm = modelo(X_lm, Y_lm)

        # Funcao de perda combinada
        loss_total = (
            PESO_INST * loss_inst
            + PESO_LM * loss_lm
        )

        if not torch.isfinite(loss_total):
            raise RuntimeError("Loss nao finita")

        # Retropropagacao das duas perdas
        loss_total.backward()

        norma = torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        # Atualizacao dos parametros
        otimizador.step()

        if passo % 10 == 0:

            mlflow.log_metrics({
                "loss_batch_mista": loss_total.item(),
                "loss_batch_inst": loss_inst.item(),
                "loss_batch_lm": loss_lm.item(),
                "norma_gradientes": norma.item()
            }, step=passo)

        if passo % 100 == 0 or passo == PASSOS:

            metricas = avaliar_tudo(passo)

            salvar("ultimo.pt", passo, metricas)

            score = metricas[
                "score_validacao_mista"
            ]

            if score < melhor_score:

                melhor_score = score
                sem_melhoria = 0

                salvar("melhor.pt", passo, metricas)

                print("Melhor checkpoint salvo.")

            else:

                sem_melhoria += 1

                print(
                    "Avaliacoes sem melhoria:",
                    sem_melhoria
                )

                if sem_melhoria >= PACIENCIA:

                    print("Early stopping.")
                    break

    # =================================
    # 7. GERACAO AUTORREGRESSIVA
    # =================================

    melhor = torch.load(
        saida / "melhor.pt",
        map_location="cpu",
        weights_only=True
    )

    modelo.load_state_dict(melhor["modelo"])
    modelo.eval()

    @torch.no_grad()
    def gerar(pergunta, limite=160):

        prompt = (
            f"Pergunta: {pergunta}\nResposta: "
        )

        tokens = torch.tensor(
            [codificar(prompt)],
            dtype=torch.long
        )

        resposta = []

        for _ in range(limite):

            logits, _ = modelo(
                tokens[:, -config["contexto"]:]
            )

            ultimo = logits[:, -1, :].clone()

            ultimo[:, 0] = float("-inf")

            proximo = ultimo.argmax(
                dim=-1, keepdim=True
            )

            caractere = vocabulario[
                proximo.item()
            ]

            if caractere == "\n":
                break

            resposta.append(caractere)

            tokens = torch.cat(
                [tokens, proximo], dim=1
            )

        return "".join(resposta)

    # =================================
    # 8. AVALIACAO DAS RESPOSTAS
    # =================================

    resultados = []

    print("\n--- PERGUNTAS DE VALIDACAO ---")

    for item in registros_val:

        pergunta = item["pergunta"]
        esperada = item["resposta"]

        gerada = gerar(pergunta)

        exata = (
            gerada.strip() == esperada.strip()
        )

        resultados.append({
            "pergunta": pergunta,
            "resposta_esperada": esperada,
            "resposta_gerada": gerada,
            "correspondencia_exata": exata
        })

        print("\nPergunta:", pergunta)
        print("AERIS:", gerada)
        print("Esperada:", esperada)
        print("Correspondencia exata:", exata)

    acertos = sum(
        r["correspondencia_exata"]
        for r in resultados
    )

    taxa = acertos / len(resultados)

    duracao = time.perf_counter() - inicio

    resumo = {
        "mlflow_run_id": run.info.run_id,
        "melhor_passo": melhor["passo"],
        "passos_executados": passo,
        "melhor_score_misto": melhor_score,
        "loss_inst_validacao":
            melhor["loss_inst_validacao"],
        "acc_inst_validacao":
            melhor["acc_inst_validacao"],
        "loss_val_historica":
            melhor["loss_val_historica"],
        "respostas_exatas": acertos,
        "perguntas_avaliadas": len(resultados),
        "taxa_correspondencia_exata": taxa,
        "duracao_segundos": duracao
    }

    for nome, dados in [
        ("historico.json", historico),
        ("respostas_validacao.json", resultados),
        ("resultado.json", resumo)
    ]:

        (saida / nome).write_text(
            json.dumps(
                dados,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    mlflow.log_metrics({
        "melhor_score_misto": melhor_score,
        "melhor_passo": melhor["passo"],
        "taxa_correspondencia_exata": taxa,
        "duracao_segundos": duracao
    })

    mlflow.log_artifacts(str(saida))

print("\n--- TREINAMENTO MISTO FINALIZADO ---")

for chave, valor in resumo.items():
    print(chave, ":", valor)

print("Checkpoint:", saida / "melhor.pt")
