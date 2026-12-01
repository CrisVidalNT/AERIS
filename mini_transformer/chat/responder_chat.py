
import json
import re
import unicodedata
from pathlib import Path

import torch

from modelo_chat import TransformerChat

PASTA = Path(__file__).resolve().parent

# Carregar as respostas cientificas
dados = json.loads(
    (PASTA / "dados_intencoes.json").read_text(
        encoding="utf-8-sig"
    )
)

respostas = {
    item["nome"]: item["resposta"]
    for item in dados["intencoes"]
}

# Carregar nosso Transformer treinado
checkpoint = torch.load(
    PASTA / "experimento_2" / "modelo_chat_exp2.pt",
    map_location="cpu",
    weights_only=True
)

modelo = TransformerChat(
    **checkpoint["configuracao"]
)

modelo.load_state_dict(checkpoint["modelo"])
modelo.eval()

vocabulario = checkpoint["vocabulario"]
rotulos = checkpoint["rotulos"]

char_para_id = {
    caractere: indice
    for indice, caractere in enumerate(vocabulario)
}

limite = checkpoint["configuracao"]["comprimento_maximo"]


def normalizar(texto):
    texto = texto.lower().strip()

    texto = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )

    return texto


def identificar_por_regras(pergunta):
    texto = normalizar(pergunta)

    regras = [
        ("despedida", r"^(tchau|ate logo|ate mais|obrigad|valeu)"),
        ("saudacao", r"^(oi|ola|bom dia|boa tarde|boa noite|tudo bem)"),
        ("limitacoes", r"\b(confiar|confiavel|exata|exato|previsao|futuro|limitacoes|garante)\b|tempo real"),
        ("comparacao", r"\bcompar(ar|acao|acoes)\b|\bdiferenca\b"),
        ("picos", r"\bpicos?\b|maior valor"),
        ("simulacao", r"\b(simular|simulacao|simulacoes|simulador)\b|\bgerar\b.*\b(cenario|curva)\b"),
        ("temperatura", r"\btemperatura\b|\bcalor\b|\bfrio\b"),
        ("vento", r"\bventos?\b"),
        ("pm25", r"pm2[,.]?5|particulas?|particulado"),
    ]

    for intencao, padrao in regras:
        if re.search(padrao, texto):
            return intencao

    return None


def identificar_com_transformer(pergunta):
    ids = [
        char_para_id.get(c, 1)
        for c in pergunta.lower().strip()[:limite]
    ]

    ids += [0] * (limite - len(ids))

    entrada = torch.tensor([ids], dtype=torch.long)

    with torch.inference_mode():
        logits = modelo(entrada)
        probabilidades = torch.softmax(logits, dim=1)

    confianca, indice = probabilidades.max(dim=1)

    return rotulos[indice.item()], confianca.item()


def responder(pergunta):

    texto = normalizar(pergunta)

    dominio = (
        r"pm2|polui|particul|vento|temperat|calor|frio|"
        r"simul|cenari|curva|grafico|pico|aeris|"
        r"resultad|atmosfer|qualidade do ar|"
        r"concentracao|dispersao|poluente"
    )

    intencao_regra = identificar_por_regras(pergunta)

    if intencao_regra in ["saudacao", "despedida"]:
        return respostas[intencao_regra], "regra local"

    if intencao_regra is None and not re.search(dominio, texto):
        return (
            "Posso ajudar com perguntas sobre PM2,5, "
            "vento, temperatura e simulacoes da AERIS.",
            "limite de dominio"
        )

    intencao, confianca = identificar_com_transformer(pergunta)

    if confianca >= 0.70 and intencao not in ["saudacao", "despedida"]:
        return respostas[intencao], "Transformer"

    if intencao_regra is not None:
        return respostas[intencao_regra], "regra local"

    return (
        "Ainda nao consegui entender sua pergunta. "
        "Pode reformular usando termos como PM2,5, "
        "vento, temperatura ou simulacao?",
        "baixa confianca"
    )


if __name__ == "__main__":

    print("\n--- CHAT DA AERIS 2.0 ---")
    print("Digite 'sair' para encerrar.\n")

    while True:
        pergunta = input("Voce: ").strip()

        if pergunta.lower() == "sair":
            print("AERIS: Ate mais!")
            break

        if not pergunta:
            continue

        resposta, origem = responder(pergunta)

        print("\nAERIS:", resposta)
        print("Metodo utilizado:", origem)
        print()

