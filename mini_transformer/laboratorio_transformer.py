
from pathlib import Path
import torch
import streamlit as st

from modelo_linguagem import MiniTransformer

PASTA = Path(__file__).resolve().parent

CAMINHOS = {
    "Experimento 1": (
        PASTA / "experimentos"
        / "baseline_30_frases"
        / "modelo_transformer.pt"
    ),
    "Experimento 2": (
        PASTA / "experimentos"
        / "corpus_ampliado"
        / "modelo_transformer_exp2.pt"
    )
}


@st.cache_resource
def carregar_modelos():
    modelos = {}

    for nome, caminho in CAMINHOS.items():

        checkpoint = torch.load(
            caminho,
            map_location="cpu",
            weights_only=True
        )

        modelo = MiniTransformer(
            **checkpoint["configuracao"]
        )

        modelo.load_state_dict(checkpoint["modelo"])
        modelo.eval()

        modelos[nome] = (
            modelo,
            checkpoint["vocabulario"]
        )

    return modelos


@torch.inference_mode()
def gerar_texto(
    modelo,
    vocabulario,
    inicio,
    quantidade,
    temperatura,
    top_k,
    seed
):
    char_para_id = {
        c: i for i, c in enumerate(vocabulario)
    }

    id_para_char = {
        i: c for i, c in enumerate(vocabulario)
    }

    tokens = [char_para_id[c] for c in inicio]

    gerador = torch.Generator().manual_seed(seed)

    for _ in range(quantidade):

        contexto = tokens[-modelo.contexto:]

        entrada = torch.tensor(
            [contexto],
            dtype=torch.long
        )

        logits, _ = modelo(entrada)

        logits = logits[0, -1] / temperatura

        valores, indices = torch.topk(
            logits,
            min(top_k, len(vocabulario))
        )

        filtrados = torch.full_like(
            logits,
            float("-inf")
        )

        filtrados[indices] = valores

        probabilidades = torch.softmax(
            filtrados,
            dim=-1
        )

        proximo = torch.multinomial(
            probabilidades,
            num_samples=1,
            generator=gerador
        ).item()

        tokens.append(proximo)

    return "".join(id_para_char[i] for i in tokens)


# INTERFACE
st.set_page_config(
    page_title="AERIS 2.0 - Transformer",
    layout="wide"
)

st.title("AERIS 2.0")
st.subheader("Laboratório de Modelos Transformer")

st.info(
    "Experimento acadêmico de geração de caracteres. "
    "Os modelos são didáticos e não produzem "
    "explicações científicas confiáveis."
)

modelos = carregar_modelos()

inicio = st.text_input(
    "Texto inicial",
    value="A AERIS "
)

col1, col2, col3 = st.columns(3)

with col1:
    temperatura = st.slider(
        "Temperatura de geração",
        0.2, 2.0, 0.8, 0.1
    )

with col2:
    top_k = st.slider(
        "Top-k",
        1, 20, 8
    )

with col3:
    quantidade = st.slider(
        "Caracteres gerados",
        20, 160, 100, 10
    )

seed = st.number_input(
    "Semente aleatória",
    min_value=0,
    max_value=100000,
    value=42
)

if st.button("Gerar e comparar", type="primary"):

    if not inicio:
        st.error("Digite um texto inicial.")

    else:
        vocabulario = modelos["Experimento 1"][1]

        desconhecidos = sorted(
            set(inicio) - set(vocabulario)
        )

        if desconhecidos:
            st.error(
                f"Caracteres desconhecidos: {desconhecidos}"
            )

        else:
            col_esquerda, col_direita = st.columns(2)

            for coluna, nome in zip(
                [col_esquerda, col_direita],
                modelos.keys()
            ):
                modelo, vocab = modelos[nome]

                resultado = gerar_texto(
                    modelo,
                    vocab,
                    inicio,
                    quantidade,
                    temperatura,
                    top_k,
                    int(seed)
                )

                with coluna:
                    st.subheader(nome)
                    st.text_area(
                        "Texto gerado",
                        value=resultado,
                        height=250,
                        disabled=True,
                        key=nome
                    )

st.divider()

st.caption(
    "Arquitetura: Decoder-Only Transformer | "
    "2 blocos | 2 cabeças de atenção | "
    "8.820 parâmetros."
)
