from pathlib import Path
import hashlib
import json
import re
import unicodedata

import torch

if __package__:
    from .modelo import ModeloLinguagem
else:
    from modelo import ModeloLinguagem


RAIZ = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    RAIZ / "models/linguagem/ajustes"
    / "conceitual_20261208_122703_326530"
    / "melhor.pt"
)


class AerisGenerativa:

    def __init__(self, caminho=CHECKPOINT):

        self.checkpoint = torch.load(
            caminho,
            map_location="cpu",
            weights_only=True
        )

        self.config = self.checkpoint[
            "configuracao"
        ]

        self.vocabulario = self.checkpoint[
            "vocabulario"
        ]

        self.conceitos = self.checkpoint[
            "conceitos"
        ]

        self.largura = self.checkpoint[
            "largura_prompt"
        ]

        self.contexto = self.config[
            "contexto"
        ]

        self.stoi = {
            t: i for i, t
            in enumerate(self.vocabulario)
        }

        self.ids_conceitos = torch.tensor(
            [
                self.stoi[c]
                for c in self.conceitos
            ],
            dtype=torch.long
        )

        self.modelo = ModeloLinguagem(
            **self.config
        )

        self.modelo.load_state_dict(
            self.checkpoint["modelo"]
        )

        self.modelo.eval()

    def codificar(self, texto):

        partes = re.findall(
            r"\w+|[^\w\s]|\s+",
            texto,
            flags=re.UNICODE
        )

        ids = []

        for parte in partes:

            if parte in self.stoi:

                ids.append(
                    self.stoi[parte]
                )

            else:

                ids.extend(
                    self.stoi.get(
                        c, self.stoi["<UNK>"]
                    )
                    for c in parte
                )

        return ids

    def montar_prompt(self, pergunta):

        pergunta = unicodedata.normalize(
            "NFC", pergunta
        ).casefold().strip()

        if not pergunta:
            raise ValueError("Pergunta vazia")

        ids = self.codificar(pergunta)

        ids.append(self.stoi["<SEP>"])

        if len(ids) > self.largura:
            raise ValueError(
                "Pergunta longa demais"
            )

        return (
            [self.stoi["<PAD>"]]
            * (self.largura - len(ids))
            + ids
        )

    @torch.inference_mode()
    def gerar_lote(self, perguntas):

        tokens = torch.tensor(
            [
                self.montar_prompt(p)
                for p in perguntas
            ],
            dtype=torch.long
        )

        # ETAPA 1 - PREVISAO CONCEITUAL

        logits, _ = self.modelo(tokens)

        logits_conceitos = logits[
            :, -1, :
        ].index_select(
            -1, self.ids_conceitos
        )

        probabilidades = torch.softmax(
            logits_conceitos,
            dim=-1
        )

        valores, indices = (
            probabilidades.topk(2, dim=-1)
        )

        previsoes = indices[:, 0]

        conceitos_previstos = [
            self.conceitos[i]
            for i in previsoes.tolist()
        ]

        token_conceito = self.ids_conceitos[
            previsoes
        ].unsqueeze(1)

        tokens = torch.cat(
            [tokens, token_conceito],
            dim=1
        )

        # ETAPA 2 - GERACAO AUTORREGRESSIVA

        respostas = [
            [] for _ in perguntas
        ]

        encerradas = torch.zeros(
            len(perguntas),
            dtype=torch.bool
        )

        proibidos = [
            self.stoi["<PAD>"],
            self.stoi["<UNK>"],
            self.stoi["<SEP>"]
        ] + self.ids_conceitos.tolist()

        eos = self.stoi["<EOS>"]

        for _ in range(
            self.contexto - self.largura
        ):

            logits, _ = self.modelo(tokens)

            ultimo = logits[:, -1, :].clone()

            ultimo[:, proibidos] = float("-inf")

            proximo = ultimo.argmax(dim=-1)

            proximo[encerradas] = eos

            for i, token in enumerate(
                proximo.tolist()
            ):

                if encerradas[i]:
                    continue

                if token == eos:

                    encerradas[i] = True

                else:

                    respostas[i].append(
                        self.vocabulario[token]
                    )

            if encerradas.all():
                break

            tokens = torch.cat(
                [tokens, proximo.unsqueeze(1)],
                dim=1
            )

        return [
            {
                "resposta": "".join(
                    respostas[i]
                ).strip(),
                "conceito": conceitos_previstos[i],
                "probabilidade_conceito":
                    valores[i, 0].item(),
                "margem_conceitual": (
                    valores[i, 0]
                    - valores[i, 1]
                ).item(),
                "encerramento_eos":
                    encerradas[i].item()
            }
            for i in range(len(perguntas))
        ]

    def gerar(self, pergunta):

        return self.gerar_lote(
            [pergunta]
        )[0]


# ======================================
# AVALIACAO DO CHECKPOINT CONGELADO
# ======================================

def avaliar():

    import mlflow

    torch.set_num_threads(4)

    aeris = AerisGenerativa()

    pasta = (
        RAIZ / "data/linguagem/gold"
        / "versao_03_conceitual"
    )

    def carregar(nome):

        bruto = (
            pasta / f"{nome}.jsonl"
        ).read_bytes()

        esperado = aeris.checkpoint[
            "hashes_corpus"
        ][nome]["sha256"]

        assert hashlib.sha256(
            bruto
        ).hexdigest() == esperado

        return [
            json.loads(linha)
            for linha in bruto.decode(
                "utf-8"
            ).splitlines()
            if linha.strip()
        ]

    def avaliar_conjunto(registros):

        resultados = []

        for i in range(
            0, len(registros), 16
        ):

            grupo = registros[i:i+16]

            previsoes = aeris.gerar_lote(
                [r["pergunta"] for r in grupo]
            )

            for item, previsao in zip(
                grupo, previsoes
            ):

                resultados.append({
                    "pergunta": item["pergunta"],
                    "resposta_esperada":
                        item["resposta"],
                    "conceito_esperado":
                        item["conceito"],
                    **previsao,
                    "conceito_correto": (
                        previsao["conceito"]
                        == item["conceito"]
                    ),
                    "resposta_exata": (
                        previsao["resposta"].strip()
                        == item["resposta"].strip()
                    )
                })

        return resultados

    # Primeiro reproduzir a validacao original.

    validacao = avaliar_conjunto(
        carregar("validacao")
    )

    conceitos_val = sum(
        r["conceito_correto"]
        for r in validacao
    )

    exatas_val = sum(
        r["resposta_exata"]
        for r in validacao
    )

    print("\n--- REPRODUCAO DA VALIDACAO ---")
    print("Conceitos:", conceitos_val)
    print("Respostas exatas:", exatas_val)

    assert conceitos_val == 19
    assert exatas_val == 19

    print("Reproducibilidade: OK")

    # Somente agora abrir o conjunto de teste.

    teste = avaliar_conjunto(
        carregar("teste")
    )

    print("\n--- TESTE RESERVADO ---")

    for item in teste:

        print("\nPergunta:", item["pergunta"])
        print("AERIS:", item["resposta"])
        print("Esperada:", item["resposta_esperada"])
        print("Conceito correto:",
              item["conceito_correto"])
        print("Resposta exata:",
              item["resposta_exata"])
        print("Probabilidade do conceito:",
              round(
                  item["probabilidade_conceito"],
                  4
              ))

    total = len(teste)

    conceitos_corretos = sum(
        r["conceito_correto"]
        for r in teste
    )

    exatas = sum(
        r["resposta_exata"]
        for r in teste
    )

    resumo = {
        "checkpoint": str(CHECKPOINT),
        "sha256_checkpoint": hashlib.sha256(
            CHECKPOINT.read_bytes()
        ).hexdigest(),
        "melhor_passo":
            aeris.checkpoint["passo"],
        "perguntas_teste": total,
        "conceitos_corretos":
            conceitos_corretos,
        "respostas_exatas": exatas,
        "acuracia_conceitual":
            conceitos_corretos / total,
        "taxa_respostas_exatas":
            exatas / total
    }

    destino = RAIZ / "docs/linguagem"

    destino.mkdir(
        parents=True, exist_ok=True
    )

    arquivo = destino / "avaliacao_conceitual.json"

    arquivo.write_text(
        json.dumps({
            "resumo": resumo,
            "validacao": validacao,
            "teste": teste
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    mlflow.set_tracking_uri(
        "sqlite:///" + str(
            RAIZ / "mlflow.db"
        ).replace("\\", "/")
    )

    mlflow.set_experiment(
        "AERIS_Avaliacao_Conceitual"
    )

    with mlflow.start_run(
        run_name="teste_reservado_v03"
    ):

        mlflow.log_params({
            "run_treinamento":
                "eb0d3878dcef42ffb0626df427719176",
            "sha256_checkpoint":
                resumo["sha256_checkpoint"],
            "checkpoint_passo":
                resumo["melhor_passo"]
        })

        mlflow.log_metrics({
            "acuracia_conceitual_teste":
                resumo["acuracia_conceitual"],
            "taxa_respostas_exatas_teste":
                resumo["taxa_respostas_exatas"]
        })

        mlflow.log_artifact(str(arquivo))

    print("\n--- RESULTADO FINAL ---")

    for chave, valor in resumo.items():
        print(chave, ":", valor)

    print("Relatorio:", arquivo)


if __name__ == "__main__":
    avaliar()
