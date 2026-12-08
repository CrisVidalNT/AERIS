# Reprodutibilidade e operação

## Ambiente

Python, PyTorch CPU, NumPy, FastAPI, DVC e MLflow.

As dependências estão registradas nos arquivos
requirements.txt e requirements-api.txt.

## Checkpoints selecionados

Diretório:

models/linguagem/ajustes/ampliado_v05_20261208_130910_057834/

Arquivos necessários:

- classificador.pt
- decoder.pt
- politica.json

SHA-256 do Decoder:

40b08202a55c81c59fa5b21a30929fcb5dfdb7b905de866bfdbcf33cb8204fae

SHA-256 do classificador:

5a676216df117b8beef79c166ad0e88a73fd804e64c8de87b5d5be1f9debd716

A inferência verifica a correspondência dos checkpoints
com a política de abstenção.

## DVC

Os corpora Gold, os lotes científicos e os modelos
experimentais foram versionados.

O remote aeris_storage é um diretório local externo
ao repositório Git.

Para restaurar os modelos, é necessário ter acesso
ao armazenamento DVC original e executar:

    dvc pull models/linguagem.dvc

Para recuperar todos os artefatos versionados:

    dvc pull

O GitHub armazena as referências DVC, não necessariamente
os próprios checkpoints.

O armazenamento local não constitui backup externo.

## Treinamento v05

    python linguagem_generativa/treinar_ampliado_v05.py

A execução requer acesso ao corpus Gold v05 lote 02.

Cada treinamento cria um novo diretório de checkpoints.
A inferência aponta explicitamente para o modelo selecionado.

## MLflow

    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

O histórico completo do MLflow depende do banco de dados
e do armazenamento de artefatos locais.

## Testes

    python -m pytest tests -q

## Execução local

    python -m uvicorn servidor_aeris:app --host 127.0.0.1 --port 8003

## Docker

    docker compose -p projeto_final -f docker-compose.aeris.yml up -d --build

## Serviços

- AERIS: http://127.0.0.1:8002
- Swagger: http://127.0.0.1:8002/docs
- Prometheus: http://127.0.0.1:9090
- Grafana: http://127.0.0.1:3000
- MLflow: http://127.0.0.1:5000

## Endpoints

- POST /api/chat
- POST /api/gerar
- GET /health
- GET /health/generativa
- GET /metrics

O Docker da API utiliza somente os arquivos necessários
à inferência, sem carregar os corpora ou o MLflow.
