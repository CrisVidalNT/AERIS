from pathlib import Path
from datetime import datetime
from collections import Counter

import hashlib
import json
import os
import re
import sys
import time
import unicodedata

import torch
import torch.nn.functional as F
import mlflow

from torch.nn.utils.rnn import pad_sequence
from modelo import ModeloLinguagem
from tokenizador import carregar_gold, obter_batch

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ)

GOLD = RAIZ / "data/linguagem/gold"

PASSOS = 2400
BATCH = 16
LR = 0.0007
CONTEXTO = 128
LARGURA = 64
SEMENTE = 42

torch.manual_seed(SEMENTE)
torch.set_num_threads(4)

rng = torch.Generator()
rng.manual_seed(SEMENTE)

inicio = time.perf_counter()

# =====================================
# 1. CARREGAMENTO DOS DADOS
# =====================================

textos, manifesto_base = carregar_gold(
    GOLD / "versao_01"
)

pasta = GOLD / "versao_03_conceitual"

manifesto = json.loads(
    (pasta / "manifesto.json").read_text(
        encoding="utf-8-sig"
    )
)

def carregar(nome):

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

treino = carregar("treino")
validacao = carregar("validacao")

assert len(treino) == 288
assert len(validacao) == 24

# O conjunto de teste permanece fechado.

# =====================================
# 2. TOKENIZACAO HIBRIDA
# =====================================

PAD = "<PAD>"
UNK = "<UNK>"
SEP = "<SEP>"
EOS = "<EOS>"

conceitos = sorted({
    r["conceito"] for r in treino
})

assert len(conceitos) == 24

def normalizar(texto):

    return unicodedata.normalize(
        "NFC", texto
    ).casefold().strip()

def segmentar(texto):

    return re.findall(
        r"\w+|[^\w\s]|\s+",
        texto,
        flags=re.UNICODE
    )

fontes = [textos["treino"]]

for item in treino:

    fontes.append(
        normalizar(item["pergunta"])
    )

    fontes.append(item["resposta"])

frequencias = Counter()

for texto in fontes:
    frequencias.update(segmentar(texto))

caracteres = sorted(
    set("".join(fontes))
)

palavras = sorted(
    p for p, freq in frequencias.items()
    if len(p) > 1
    and p.isalnum()
    and freq >= 2
)

vocabulario = (
    [PAD, UNK, SEP, EOS]
    + conceitos
    + caracteres
    + palavras
)

assert len(vocabulario) == len(set(vocabulario))

stoi = {
    t: i for i, t in enumerate(vocabulario)
}

ids_conceitos = torch.tensor(
    [stoi[c] for c in conceitos],
    dtype=torch.long
)

classes = {
    c: i for i, c in enumerate(conceitos)
}

def codificar(texto):

    ids = []

    for parte in segmentar(texto):

        if parte in stoi:

            ids.append(stoi[parte])

        else:

            ids.extend(
                stoi.get(c, stoi[UNK])
                for c in parte
            )

    return ids

def decodificar(ids):

    return "".join(
        vocabulario[i] for i in ids
    )

for texto in fontes:

    assert decodificar(
        codificar(texto)
    ) == texto

def montar_prompt(pergunta):

    ids = codificar(
        normalizar(pergunta)
    )

    ids.append(stoi[SEP])

    if len(ids) > LARGURA:
        raise ValueError("Pergunta longa demais")

    return (
        [stoi[PAD]] * (LARGURA - len(ids))
        + ids
    )

# =====================================
# 3. PREPARACAO INSTRUCIONAL
# =====================================

def preparar(registros):

    exemplos = []
    desconhecidos = 0

    for item in registros:

        prefixo = montar_prompt(
            item["pergunta"]
        )

        resposta = codificar(
            item["resposta"]
        )

        desconhecidos += prefixo.count(
            stoi[UNK]
        )

        assert stoi[UNK] not in resposta

        ids = (
            prefixo
            + [stoi[item["conceito"]]]
            + resposta
            + [stoi[EOS]]
        )

        assert len(ids) - 1 <= CONTEXTO

        tokens = torch.tensor(
            ids, dtype=torch.long
        )

        X = tokens[:-1]

        Y = tokens[1:].clone()

        # A loss da resposta ignora
        # o prompt e o token conceitual.

        Y[:LARGURA] = -100

        classe = classes[
            item["conceito"]
        ]

        exemplos.append((X, Y, classe))

    print(
        "Tokens desconhecidos nas perguntas:",
        desconhecidos
    )

    return exemplos

print("\nPreparando treino:")
dados_treino = preparar(treino)

print("\nPreparando validacao:")
dados_val = preparar(validacao)

dados_lm = torch.tensor(
    codificar(textos["treino"]),
    dtype=torch.long
)

dados_lm_val = torch.tensor(
    codificar(textos["validacao"]),
    dtype=torch.long
)

def montar_batch(exemplos, indices):

    X = pad_sequence(
        [exemplos[i][0] for i in indices],
        batch_first=True,
        padding_value=stoi[PAD]
    )

    Y = pad_sequence(
        [exemplos[i][1] for i in indices],
        batch_first=True,
        padding_value=-100
    )

    C = torch.tensor(
        [exemplos[i][2] for i in indices],
        dtype=torch.long
    )

    return X, Y, C

# =====================================
# 4. MODELO
# =====================================

config = {
    "vocab_size": len(vocabulario),
    "d_model": 64,
    "num_heads": 4,
    "num_camadas": 2,
    "contexto": CONTEXTO,
    "dropout": 0.1
}

modelo = ModeloLinguagem(**config)

parametros = sum(
    p.numel() for p in modelo.parameters()
)

otimizador = torch.optim.AdamW(
    modelo.parameters(),
    lr=LR,
    weight_decay=0.01
)

def forward_instrucional(X, Y, C):

    logits, loss_resposta = modelo(X, Y)

    # Os logits da ultima posicao do prompt
    # sao utilizados para prever o conceito.

    logits_conceitos = logits[
        :, LARGURA - 1, :
    ].index_select(
        -1, ids_conceitos
    )

    loss_conceito = F.cross_entropy(
        logits_conceitos, C
    )

    return (
        logits,
        logits_conceitos,
        loss_conceito,
        loss_resposta
    )

# =====================================
# 5. INFERENCIA REAL
# =====================================

@torch.no_grad()
def gerar_lote(perguntas, conceitos_oraculo=None):

    modelo.eval()

    tokens = torch.tensor(
        [montar_prompt(p) for p in perguntas],
        dtype=torch.long
    )

    logits, _ = modelo(tokens)

    logits_conceitos = logits[
        :, -1, :
    ].index_select(
        -1, ids_conceitos
    )

    previsoes = logits_conceitos.argmax(
        dim=-1
    )

    previstos = [
        conceitos[i]
        for i in previsoes.tolist()
    ]

    # Na inferencia normal, o conceito
    # e escolhido exclusivamente pela rede.

    if conceitos_oraculo is None:

        proximo = ids_conceitos[
            previsoes
        ].unsqueeze(1)

    else:

        # Utilizado apenas no diagnostico final.
        proximo = torch.tensor(
            [[stoi[c]] for c in conceitos_oraculo],
            dtype=torch.long
        )

    tokens = torch.cat(
        [tokens, proximo], dim=1
    )

    respostas = [
        [] for _ in perguntas
    ]

    encerradas = torch.zeros(
        len(perguntas),
        dtype=torch.bool
    )

    proibidos = [
        stoi[PAD],
        stoi[UNK],
        stoi[SEP]
    ] + ids_conceitos.tolist()

    for _ in range(CONTEXTO - LARGURA):

        logits, _ = modelo(tokens)

        ultimo = logits[:, -1, :].clone()

        ultimo[:, proibidos] = float("-inf")

        proximo = ultimo.argmax(dim=-1)

        proximo[encerradas] = stoi[EOS]

        for i, token in enumerate(proximo.tolist()):

            if encerradas[i]:
                continue

            if token == stoi[EOS]:

                encerradas[i] = True

            else:

                respostas[i].append(token)

        if encerradas.all():
            break

        tokens = torch.cat(
            [tokens, proximo.unsqueeze(1)],
            dim=1
        )

    return previstos, [
        decodificar(r).strip()
        for r in respostas
    ]

# =====================================
# 6. AVALIACAO
# =====================================

@torch.no_grad()
def avaliar(exemplos):

    modelo.eval()

    soma_conceito = 0.0
    soma_resposta = 0.0

    total_conceitos = 0
    total_tokens = 0

    acertos_conceitos = 0
    acertos_tokens = 0

    for i in range(0, len(exemplos), BATCH):

        indices = list(range(
            i, min(i + BATCH, len(exemplos))
        ))

        X, Y, C = montar_batch(
            exemplos, indices
        )

        logits, lc, pc, pr = (
            forward_instrucional(X, Y, C)
        )

        mascara = Y != -100

        n = mascara.sum().item()

        soma_conceito += pc.item() * len(C)
        soma_resposta += pr.item() * n

        acertos_conceitos += (
            lc.argmax(dim=-1) == C
        ).sum().item()

        acertos_tokens += (
            (logits.argmax(dim=-1) == Y)
            & mascara
        ).sum().item()

        total_conceitos += len(C)
        total_tokens += n

    return {
        "loss_conceito":
            soma_conceito / total_conceitos,
        "acc_conceito":
            acertos_conceitos / total_conceitos,
        "loss_resposta":
            soma_resposta / total_tokens,
        "acc_tokens_resposta":
            acertos_tokens / total_tokens
    }

@torch.no_grad()
def avaliar_linguagem():

    modelo.eval()

    soma = 0.0
    total = 0

    for i in range(
        0, len(dados_lm_val) - 1, CONTEXTO
    ):

        trecho = dados_lm_val[
            i:i + CONTEXTO + 1
        ]

        X = trecho[:-1].unsqueeze(0)
        Y = trecho[1:].unsqueeze(0)

        _, loss = modelo(X, Y)

        soma += loss.item() * Y.numel()
        total += Y.numel()

    return soma / total

def avaliar_geracao(oraculo=False):

    resultados = []

    for i in range(0, len(validacao), BATCH):

        grupo = validacao[i:i+BATCH]

        previstos, respostas = gerar_lote(
            [r["pergunta"] for r in grupo],
            conceitos_oraculo=(
                [r["conceito"] for r in grupo]
                if oraculo else None
            )
        )

        for item, conceito, resposta in zip(
            grupo, previstos, respostas
        ):

            resultados.append({
                "pergunta": item["pergunta"],
                "conceito_esperado":
                    item["conceito"],
                "conceito_previsto": conceito,
                "conceito_correto": (
                    conceito == item["conceito"]
                ),
                "resposta_esperada":
                    item["resposta"],
                "resposta_gerada": resposta,
                "exata": (
                    resposta.strip()
                    == item["resposta"].strip()
                )
            })

    return resultados

# =====================================
# 7. CHECKPOINTS E MLFLOW
# =====================================

identificador = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

saida = (
    RAIZ / "models/linguagem/ajustes"
    / f"conceitual_{identificador}"
)

saida.mkdir(parents=True, exist_ok=False)

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "AERIS_Aprendizagem_Conceitual"
)

melhor_criterio = (-1, -1, float("-inf"))
melhor_passo = 0

historico = []

def validar(passo):

    global melhor_criterio
    global melhor_passo

    mt = avaliar(dados_treino)
    mv = avaliar(dados_val)

    perda_lm = avaliar_linguagem()

    resultados = avaliar_geracao()

    exatas = sum(
        r["exata"] for r in resultados
    )

    conceitos_corretos = sum(
        r["conceito_correto"]
        for r in resultados
    )

    metricas = {
        **{
            f"treino_{k}": v
            for k, v in mt.items()
        },
        **{
            f"validacao_{k}": v
            for k, v in mv.items()
        },
        "loss_validacao_linguagem": perda_lm,
        "respostas_exatas": exatas,
        "conceitos_corretos":
            conceitos_corretos,
        "taxa_respostas_exatas":
            exatas / len(validacao)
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
        f"\nLoss conceito: "
        f"{mv['loss_conceito']:.4f}"
        f"\nLoss resposta: "
        f"{mv['loss_resposta']:.4f}"
        f"\nConceitos treino: "
        f"{mt['acc_conceito']:.2%}"
        f"\nConceitos validacao: "
        f"{conceitos_corretos}/24"
        f"\nRespostas exatas: {exatas}/24"
        f"\nLoss linguagem: {perda_lm:.4f}",
        flush=True
    )

    criterio = (
        exatas,
        conceitos_corretos,
        -mv["loss_resposta"]
    )

    if criterio > melhor_criterio:

        melhor_criterio = criterio
        melhor_passo = passo

        temporario = saida / "melhor.pt.tmp"

        torch.save({
            "modelo": modelo.state_dict(),
            "otimizador": otimizador.state_dict(),
            "configuracao": config,
            "vocabulario": vocabulario,
            "conceitos": conceitos,
            "largura_prompt": LARGURA,
            "tokenizador": "hibrido_conceitual_v1",
            "tipo": "decoder_multitarefa",
            "passo": passo,
            "metricas": metricas,
            "hashes_corpus": manifesto["conjuntos"],
            "sha256_corpus_base": manifesto_base[
                "conjuntos"
            ]["treino"]["sha256"]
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

    return exatas, conceitos_corretos

# =====================================
# 8. TREINAMENTO MULTITAREFA
# =====================================

print("\n--- AERIS CONCEITUAL ---")
print("Parametros:", parametros)
print("Vocabulario:", len(vocabulario))
print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Conceitos:", len(conceitos))

with mlflow.start_run(
    run_name=f"conceitual_{identificador}"
) as run:

    mlflow.log_params({
        **config,
        "parametros": parametros,
        "largura_prompt": LARGURA,
        "batch_size": BATCH,
        "learning_rate": LR,
        "passos_maximos": PASSOS,
        "peso_conceito": 0.50,
        "peso_resposta": 0.45,
        "peso_linguagem": 0.05,
        "semente": SEMENTE,
        "corpus": "versao_03_conceitual",
        "sha256_treino": manifesto[
            "conjuntos"
        ]["treino"]["sha256"],
        "sha256_validacao": manifesto[
            "conjuntos"
        ]["validacao"]["sha256"]
    })

    print("MLflow Run ID:", run.info.run_id)

    validar(0)

    for passo in range(1, PASSOS + 1):

        modelo.train()

        indices = torch.randint(
            0,
            len(dados_treino),
            (BATCH,),
            generator=rng
        ).tolist()

        X, Y, C = montar_batch(
            dados_treino, indices
        )

        X_lm, Y_lm = obter_batch(
            dados_lm,
            CONTEXTO,
            4,
            rng
        )

        otimizador.zero_grad()

        _, _, loss_conceito, loss_resposta = (
            forward_instrucional(X, Y, C)
        )

        _, loss_lm = modelo(
            X_lm, Y_lm
        )

        loss = (
            0.50 * loss_conceito
            + 0.45 * loss_resposta
            + 0.05 * loss_lm
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Loss nao finita"
            )

        loss.backward()

        norma = torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            1.0,
            error_if_nonfinite=True
        )

        otimizador.step()

        if passo % 50 == 0:

            mlflow.log_metrics({
                "loss_total": loss.item(),
                "loss_conceito":
                    loss_conceito.item(),
                "loss_resposta":
                    loss_resposta.item(),
                "loss_linguagem":
                    loss_lm.item(),
                "norma_gradientes":
                    norma.item()
            }, step=passo)

            print(
                f"Treinando {passo}/{PASSOS}"
                f" | Loss: {loss.item():.4f}",
                flush=True
            )

        if passo % 200 == 0:

            exatas, acertos = validar(passo)

            if (
                exatas == len(validacao)
                and acertos == len(validacao)
            ):

                print(
                    "Meta de validacao atingida."
                )

                break

    # =================================
    # 9. DIAGNOSTICO DO MELHOR MODELO
    # =================================

    melhor = torch.load(
        saida / "melhor.pt",
        map_location="cpu",
        weights_only=True
    )

    modelo.load_state_dict(
        melhor["modelo"]
    )

    resultados = avaliar_geracao()

    # Diagnostico separado:
    # fornece o conceito verdadeiro apenas
    # para investigar a capacidade gerativa.

    resultados_oraculo = avaliar_geracao(
        oraculo=True
    )

    exatas_oraculo = sum(
        r["exata"]
        for r in resultados_oraculo
    )

    resumo = {
        "mlflow_run_id": run.info.run_id,
        "melhor_passo": melhor_passo,
        "passos_executados": passo,
        "conceitos_corretos":
            melhor_criterio[1],
        "respostas_exatas":
            melhor_criterio[0],
        "respostas_exatas_com_oraculo":
            exatas_oraculo,
        "perguntas_validacao": len(validacao),
        "parametros": parametros,
        "vocabulario": len(vocabulario),
        "duracao_segundos":
            time.perf_counter() - inicio
    }

    for nome, conteudo in [
        ("historico.json", historico),
        ("resultado.json", resumo),
        ("respostas_validacao.json", resultados),
        ("diagnostico_oraculo.json",
            resultados_oraculo),
        ("vocabulario.json", vocabulario)
    ]:

        (saida / nome).write_text(
            json.dumps(
                conteudo,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    mlflow.log_metrics({
        "melhor_passo": melhor_passo,
        "melhor_total_exatas":
            melhor_criterio[0],
        "melhor_total_conceitos":
            melhor_criterio[1],
        "respostas_exatas_oraculo":
            exatas_oraculo,
        "duracao_segundos":
            resumo["duracao_segundos"]
    })

    mlflow.log_artifacts(str(saida))

print("\n--- RESPOSTAS DE VALIDACAO ---")

for item in resultados:

    print("\nPergunta:", item["pergunta"])
    print("Conceito esperado:",
          item["conceito_esperado"])
    print("Conceito previsto:",
          item["conceito_previsto"])
    print("AERIS:", item["resposta_gerada"])
    print("Esperada:", item["resposta_esperada"])
    print("Exata:", item["exata"])

print("\n--- TREINAMENTO FINALIZADO ---")

for chave, valor in resumo.items():
    print(chave, ":", valor)

print("Checkpoint:", saida / "melhor.pt")
