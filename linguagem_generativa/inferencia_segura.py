from pathlib import Path
import hashlib
import json

if __package__:
    from .inferencia_combinada import (
        AerisCombinada, CHECKPOINT_LEXICAL
    )
    from .inferencia_conceitual import CHECKPOINT
else:
    from inferencia_combinada import (
        AerisCombinada, CHECKPOINT_LEXICAL
    )
    from inferencia_conceitual import CHECKPOINT

RAIZ = Path(__file__).resolve().parents[1]

PASTA_POLITICA = (
    RAIZ / "docs/linguagem"
    / "abstencao_20261208_124932_385042"
)

POLITICA = PASTA_POLITICA / "politica.json"

AVISO = (
    "Ainda nao possuo conhecimento suficiente "
    "para responder a essa pergunta com confianca. "
    "Tente reformula-la."
)

def sha256(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()


class AerisSegura:

    def __init__(self):

        self.politica = json.loads(
            POLITICA.read_text(encoding="utf-8")
        )

        # Verifica a identidade dos modelos avaliados.

        if sha256(CHECKPOINT) != (
            self.politica["sha256_decoder"]
        ):
            raise RuntimeError("Decoder diferente do avaliado")

        if sha256(CHECKPOINT_LEXICAL) != (
            self.politica["sha256_classificador"]
        ):
            raise RuntimeError("Classificador diferente do avaliado")

        self.aeris = AerisCombinada()

    def abster(self, motivo):

        return {
            "resposta": AVISO,
            "abstencao": True,
            "motivo": motivo,
            "metodo": "abstencao"
        }

    def gerar(self, pergunta):

        if not isinstance(pergunta, str) or not pergunta.strip():
            return self.abster("entrada_invalida")

        try:

            self.aeris.aeris.montar_prompt(pergunta)

            previsao = self.aeris.identificar(pergunta)

        except ValueError:

            return self.abster("entrada_invalida")

        p = previsao["probabilidade_conceito"]
        m = previsao["margem_conceitual"]

        if (
            self.politica["bloquear_tudo"]
            or not (
                p >= self.politica["limite_probabilidade"]
                and m >= self.politica["limite_margem"]
            )
        ):

            return self.abster("incerteza_conceitual")

        # Somente perguntas aprovadas chegam ao Decoder.

        resultado = self.aeris.gerar(pergunta)

        if not (
            resultado["encerramento_eos"]
            and resultado["resposta"].strip()
        ):

            return self.abster("geracao_incompleta")

        return {
            **resultado,
            "abstencao": False,
            "metodo": "classificador_lexical_decoder"
        }


if __name__ == "__main__":

    import torch

    torch.set_num_threads(4)

    aeris = AerisSegura()

    relatorio = json.loads(
        (PASTA_POLITICA / "avaliacao.json").read_text(
            encoding="utf-8"
        )
    )

    print("\n--- DIAGNOSTICO DE ENTRADAS INVALIDAS ---")

    for item in relatorio["teste_dominio"]:

        if not item["entrada_valida"]:
            print("Pergunta:", item["pergunta"])
            print("Motivo:", item.get("erro"))

    print("\n--- REPRODUCAO DA POLITICA ---")

    total = 0
    aceitas = 0
    recusadas = 0

    for conjunto in ["teste_dominio", "teste_externo"]:

        for item in relatorio[conjunto]:

            resultado = aeris.gerar(item["pergunta"])

            assert (
                not resultado["abstencao"]
            ) == item["aceita"]

            if item["aceita"]:

                assert resultado["resposta"] == item["resposta"]
                aceitas += 1

            else:

                assert resultado["metodo"] == "abstencao"
                recusadas += 1

            total += 1

    print("Perguntas verificadas:", total)
    print("Respostas liberadas:", aceitas)
    print("Abstencoes:", recusadas)
    print("Reproducibilidade: OK")

    print("\n--- AERIS INTERATIVA ---")
    print("Digite sair para encerrar.")

    while True:

        pergunta = input("\nVoce: ").strip()

        if pergunta.casefold() == "sair":
            break

        resultado = aeris.gerar(pergunta)

        print("AERIS:", resultado["resposta"])
