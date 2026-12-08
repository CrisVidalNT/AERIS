from pathlib import Path

import argparse
import sys
import torch

from modelo import ModeloLinguagem

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parents[1]

torch.set_num_threads(4)


class GeradorTexto:

    def __init__(self, caminho):

        checkpoint = torch.load(
            caminho,
            map_location="cpu",
            weights_only=True
        )

        self.config = checkpoint["configuracao"]

        self.vocabulario = checkpoint["vocabulario"]

        self.stoi = {
            c: i for i, c
            in enumerate(self.vocabulario)
        }

        self.modelo = ModeloLinguagem(
            **self.config
        )

        self.modelo.load_state_dict(
            checkpoint["modelo"]
        )

        self.modelo.eval()

        self.passo = checkpoint["passo"]

        self.loss = checkpoint["loss_validacao"]

    @torch.no_grad()
    def gerar(
        self,
        prompt,
        max_tokens=160,
        temperatura=0.7,
        top_k=5,
        semente=42
    ):

        if not prompt:
            raise ValueError("Prompt vazio")

        if temperatura <= 0:
            raise ValueError(
                "Temperatura deve ser positiva"
            )

        if top_k < 1:
            raise ValueError(
                "top_k deve ser positivo"
            )

        gerador = torch.Generator()

        gerador.manual_seed(semente)

        entrada = [
            self.stoi.get(c, 0)
            for c in prompt
        ]

        tokens = torch.tensor(
            [entrada], dtype=torch.long
        )

        novos_tokens = []

        for _ in range(max_tokens):

            contexto = tokens[
                :, -self.config["contexto"]:
            ]

            # Forward pass
            logits, _ = self.modelo(contexto)

            # Logits da ultima posicao
            logits = logits[:, -1, :]

            # Temperatura
            logits = logits / temperatura

            # Bloqueia o token desconhecido
            logits[:, 0] = float("-inf")

            # Seleciona os tokens mais provaveis
            valores, indices = torch.topk(
                logits,
                k=min(
                    top_k,
                    len(self.vocabulario) - 1
                )
            )

            # Logits para probabilidades
            probabilidades = torch.softmax(
                valores, dim=-1
            )

            # Amostragem probabilistica
            escolha = torch.multinomial(
                probabilidades,
                num_samples=1,
                generator=gerador
            )

            proximo = indices.gather(
                1, escolha
            )

            # Geracao autorregressiva
            tokens = torch.cat(
                [tokens, proximo], dim=1
            )

            novos_tokens.append(
                proximo.item()
            )

        return "".join(
            self.vocabulario[i]
            for i in novos_tokens
        )


def selecionar_checkpoint():

    caminhos = list(
        (RAIZ / "models/linguagem")
        .glob("experimento_*/melhor.pt")
    )

    if not caminhos:
        raise RuntimeError(
            "Nenhum checkpoint encontrado"
        )

    candidatos = []

    for caminho in caminhos:

        checkpoint = torch.load(
            caminho,
            map_location="cpu",
            weights_only=True
        )

        candidatos.append((
            checkpoint["loss_validacao"],
            caminho
        ))

    return min(
        candidatos,
        key=lambda item: item[0]
    )[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None
    )

    parser.add_argument(
        "--interativo",
        action="store_true"
    )

    args = parser.parse_args()

    caminho = (
        Path(args.checkpoint)
        if args.checkpoint
        else selecionar_checkpoint()
    )

    gerador = GeradorTexto(caminho)

    print("\n--- AERIS GENERATIVA ---")
    print("Checkpoint:", caminho)
    print("Passo:", gerador.passo)
    print("Loss validacao:", gerador.loss)

    if args.interativo:

        while True:

            pergunta = input(
                "\nVoce: "
            ).strip()

            if pergunta.lower() == "sair":
                break

            if not pergunta:
                continue

            prompt = (
                f"Pergunta: {pergunta}"
                "\nResposta: "
            )

            resposta = gerador.gerar(prompt)

            print("AERIS:", resposta)

    else:

        prompts = [
            "A AERIS",
            "A poluição atmosférica",
            "Pergunta: O que é PM2,5?\nResposta: ",
            "Pergunta: O que é a AERIS?\nResposta: ",
            "Pergunta: Como o vento influencia a poluição?\nResposta: ",
            "Pergunta: Por que devemos medir os poluentes do ar?\nResposta: "
        ]

        for prompt in prompts:

            print("\nPROMPT:")
            print(prompt)

            print("\nTEXTO GERADO:")
            print(gerador.gerar(prompt))

            print("-" * 60)


if __name__ == "__main__":
    main()
