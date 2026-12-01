
from pathlib import Path
import hashlib
import mlflow

PASTA = Path(__file__).resolve().parent

mlflow.set_tracking_uri(
    f"sqlite:///{(PASTA / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("AERIS_CVAE")

arquivo_dados = (
    PASTA / "data" / "processed"
    / "aeris_dias_completos.npz"
)

arquivo_modelo = (
    PASTA / "models" / "aeris_cvae_lambda3.npz"
)

hash_dados = hashlib.sha256(
    arquivo_dados.read_bytes()
).hexdigest()

parametros = {
    "arquitetura": "CVAE",
    "framework": "NumPy",
    "otimizador": "Adam manual",
    "retropropagacao": "Manual",
    "semente": 42,
    "dimensao_latente": 4,
    "dimensao_oculta": 48,
    "numero_condicoes": 2,
    "condicoes": "Temperatura e vento",
    "horas_saida": 24,
    "beta_kl": 0.02,
    "epocas": 160,
    "batch_size": 64,
    "learning_rate": 0.002,
    "dias_treino": 878,
    "dias_validacao": 188,
    "dias_teste": 189,
    "cenarios_por_dia": 16,
    "estacao": "Aotizhongxin",
    "divisao_dados": "Cronologica",
    "hash_sha256_dados_atuais": hash_dados
}

indicadores = [
    "media_diaria_mediana",
    "media_diaria_p90",
    "pico_diario_mediana",
    "pico_diario_p90",
    "variacao_horaria_mediana",
    "variacao_horaria_p90"
]

observados_val = [
    58.27, 163.81, 113.00,
    306.20, 8.76, 19.11
]

observados_teste = [
    58.67, 207.74, 126.00,
    334.40, 9.09, 21.94
]

referencia_val = [
    64.38, 161.75, 129.00,
    266.00, 9.48, 18.00
]

referencia_teste = [
    64.38, 162.77, 129.00,
    268.00, 9.48, 18.00
]

experimentos = [
    {
        "nome": "CVAE_Original_Lambda_0",
        "peso_temporal": 0.0,
        "melhor_epoca": 158,
        "reconstrucao_val": 0.1022,
        "diferencas_horarias_val": 0.0780,
        "validacao": [
            45.64, 129.68, 79.93,
            217.63, 3.59, 10.25
        ],
        "teste": [
            58.74, 158.84, 105.57,
            255.88, 4.60, 11.84
        ]
    },
    {
        "nome": "CVAE_Temporal_Lambda_3",
        "peso_temporal": 3.0,
        "melhor_epoca": 125,
        "reconstrucao_val": 0.0997,
        "diferencas_horarias_val": 0.0765,
        "validacao": [
            46.64, 136.78, 84.86,
            255.10, 3.84, 12.24
        ],
        "teste": [
            60.53, 168.65, 112.33,
            299.36, 4.96, 14.16
        ]
    }
]

for exp in experimentos:

    with mlflow.start_run(run_name=exp["nome"]) as run:

        mlflow.log_params(parametros)

        mlflow.log_param(
            "lambda_temporal",
            exp["peso_temporal"]
        )

        mlflow.set_tags({
            "projeto": "AERIS 2.0",
            "tarefa": "Geracao de cenarios ambientais",
            "modelos_externos": "nenhum",
            "tipo_registro": "Retrospectivo",
            "fonte_resultados": "Notebooks 02 e 03",
            "precisao_metricas": "Valores arredondados dos notebooks",
            "teste": "Historico previamente avaliado"
        })

        mlflow.log_metrics({
            "melhor_epoca": exp["melhor_epoca"],
            "reconstrucao_validacao": exp["reconstrucao_val"],
            "diferencas_horarias_validacao":
                exp["diferencas_horarias_val"]
        })

        for particao, gerados, observados, referencia in [
            (
                "validacao",
                exp["validacao"],
                observados_val,
                referencia_val
            ),
            (
                "teste",
                exp["teste"],
                observados_teste,
                referencia_teste
            )
        ]:

            for nome, gerado, real, ref in zip(
                indicadores,
                gerados,
                observados,
                referencia
            ):

                mlflow.log_metrics({
                    f"{particao}_{nome}_gerado": gerado,
                    f"{particao}_{nome}_observado": real,
                    f"{particao}_{nome}_referencia": ref,
                    f"{particao}_{nome}_distancia_aprox":
                        abs(gerado - real)
                })

        if exp["peso_temporal"] == 0.0:

            mlflow.log_metrics({
                "nb02_perda_validacao": 0.1861,
                "nb02_perda_treino": 0.1789,
                "nb02_kl_validacao": 4.1929
            })

            mlflow.set_tag(
                "checkpoint",
                "Modelo original nao exportado"
            )

        else:

            mlflow.log_artifact(
                str(arquivo_modelo),
                artifact_path="modelos"
            )

            mlflow.log_param(
                "hash_sha256_modelo_atual",
                hashlib.sha256(
                    arquivo_modelo.read_bytes()
                ).hexdigest()
            )

            mlflow.set_tag(
                "checkpoint",
                "Decodificador para inferencia"
            )

        for notebook in [
            "02_modelagem_generativa.ipynb",
            "03_ajuste_temporal.ipynb"
        ]:

            mlflow.log_artifact(
                str(PASTA / "notebook" / notebook),
                artifact_path="notebooks"
            )

        mlflow.log_artifact(
            str(PASTA / "relatorio_cvae.txt"),
            artifact_path="evidencias"
        )

        mlflow.log_artifact(
            str(Path(__file__).resolve()),
            artifact_path="codigo"
        )

        print("\nExperimento:", exp["nome"])
        print("Run ID:", run.info.run_id)
        print("Lambda:", exp["peso_temporal"])
        print("Melhor epoca:", exp["melhor_epoca"])
        print("Registro concluido!")

print("\n--- CVAE REGISTRADO NO MLFLOW ---")
