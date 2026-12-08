from pathlib import Path
import json
import torch

from inferencia_combinada import AerisCombinada

torch.set_num_threads(4)

aeris = AerisCombinada()
decoder = aeris.aeris

RAIZ = Path(__file__).resolve().parents[1]

pergunta = (
    "A presen\u00e7a de contaminantes no ar pode trazer "
    "consequ\u00eancias para nossa sa\u00fade?"
)

print("\n--- DIAGNOSTICO DO COMPRIMENTO ---")

ids = decoder.codificar(
    pergunta.casefold().strip()
)

print("Caracteres:", len(pergunta))
print("Tokens incluindo SEP:", len(ids) + 1)
print("Limite:", decoder.largura)

print("\n--- CLASSIFICACAO SEM RESTRICAO DO DECODER ---")

previsao = aeris.identificar(pergunta)

print("Conceito previsto:", previsao["conceito"])
print("Conceito esperado: <CONCEITO_13>")
print("Pontuacao:", previsao["probabilidade_conceito"])
print("Margem:", previsao["margem_conceitual"])

@torch.inference_mode()
def gerar_apenas_conceito(conceito):

    ids = (
        [decoder.stoi["<PAD>"]]
        * (decoder.largura - 1)
        + [decoder.stoi["<SEP>"]]
        + [decoder.stoi[conceito]]
    )

    tokens = torch.tensor(
        [ids], dtype=torch.long
    )

    proibidos = [
        decoder.stoi["<PAD>"],
        decoder.stoi["<UNK>"],
        decoder.stoi["<SEP>"]
    ] + decoder.ids_conceitos.tolist()

    resposta = []
    eos = decoder.stoi["<EOS>"]

    encerrada = False

    while tokens.size(1) <= decoder.contexto:

        logits, _ = decoder.modelo(tokens)

        ultimo = logits[:, -1, :].clone()
        ultimo[:, proibidos] = float("-inf")

        proximo = ultimo.argmax(
            dim=-1, keepdim=True
        )

        token = proximo.item()

        if token == eos:
            encerrada = True
            break

        resposta.append(
            decoder.vocabulario[token]
        )

        tokens = torch.cat(
            [tokens, proximo], dim=1
        )

    return "".join(resposta).strip(), encerrada


pasta = (
    RAIZ / "data/linguagem/gold"
    / "versao_03_conceitual"
)

validacao = [
    json.loads(linha)
    for linha in (
        pasta / "validacao.jsonl"
    ).read_text(
        encoding="utf-8"
    ).splitlines()
    if linha.strip()
]

acertos_oraculo = 0
acertos_autonomos = 0
encerramentos = 0

print("\n--- GERACAO SEM A PERGUNTA COMPLETA ---")

for item in validacao:

    previsto = aeris.identificar(
        item["pergunta"]
    )["conceito"]

    resposta, eos = gerar_apenas_conceito(
        previsto
    )

    resposta_oraculo, _ = gerar_apenas_conceito(
        item["conceito"]
    )

    correta = resposta == item["resposta"].strip()

    acertos_autonomos += correta

    acertos_oraculo += (
        resposta_oraculo == item["resposta"].strip()
    )

    encerramentos += eos

    print("\nPergunta:", item["pergunta"])
    print("AERIS:", resposta)
    print("Exata:", correta)

print("\n--- RESULTADO DO DIAGNOSTICO ---")

print("Geracao autonoma:", acertos_autonomos, "/24")
print("Geracao com oraculo:", acertos_oraculo, "/24")
print("Encerramentos EOS:", encerramentos, "/24")

print("\n--- DIAGNOSTICO DA PERGUNTA LONGA ---")

resposta, eos = gerar_apenas_conceito(
    previsao["conceito"]
)

print("Resposta experimental:", resposta)
print("EOS:", eos)
print(
    "Passaria pela politica atual:",
    previsao["margem_conceitual"] >= 0.7
)
