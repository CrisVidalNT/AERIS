python -c "from importlib.metadata import version; print('Matplotlib:',version('matplotlib')); print('IPykernel:',version('ipykernel'))"# AERIS 2.0

### Inteligência Artificial Generativa aplicada à qualidade do ar

![Python](https://img.shields.io/badge/Python-3.13-blue)
![NumPy](https://img.shields.io/badge/NumPy-CVAE-013243)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformer-EE4C2C)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Tests](https://img.shields.io/badge/Tests-23_passed-success)
![Coverage](https://img.shields.io/badge/Python_coverage-82%25-success)

## Sobre o projeto

A AERIS é uma aplicação de inteligência artificial
generativa desenvolvida para explorar cenários
sintéticos de concentração de material particulado
PM2,5, condicionados a variáveis meteorológicas.

O projeto integra conhecimentos de Big Data,
Redes Neurais e MLOps, abrangendo desde a aquisição
dos dados até a disponibilização e o monitoramento
da aplicação.

## Objetivos

- Gerar cenários ambientais de 24 horas.
- Investigar a influência das condições meteorológicas.
- Avaliar diferentes funções de perda.
- Desenvolver arquiteturas neurais próprias.
- Garantir qualidade e rastreabilidade dos dados.
- Disponibilizar uma aplicação monitorada e reproduzível.

## Arquitetura

```mermaid
flowchart TD
    A[UCI - Beijing Air Quality] --> B[Bronze - CSV]
    B --> C[Silver - Parquet]
    C --> D[Gold - Parquet]
    D --> E[CVAE - NumPy]
    E --> F[Simulador Web]
    G[Corpus ambiental] --> H[Transformer próprio]
    H --> I[Chat híbrido]
    I --> J[FastAPI]
    J --> F
    J --> K[Prometheus]
    K --> L[Grafana]
    E -. Experimentos .-> M[MLflow]
    H -. Experimentos .-> M
    B -. Versionamento .-> N[DVC]
    C -. Versionamento .-> N
    D -. Versionamento .-> N
```

## Big Data

O pipeline utiliza a arquitetura Bronze, Silver e Gold.

| Camada | Conteúdo | Formato |
|---|---|---|
| Bronze | 420.768 registros de 12 estações | CSV |
| Silver | 34.119 registros horários válidos | Parquet |
| Gold | 1.255 dias completos | Parquet |
| Compatibilidade CVAE | Matrizes de treinamento | NPZ |

A modelagem utiliza a estação Aotizhongxin.

A divisão dos dados é cronológica:

- Treinamento: 878 dias.
- Validação: 188 dias.
- Teste: 189 dias.

Os dados são versionados pelo DVC e possuem um
manifesto com hashes SHA-256.

## Redes Neurais

### Conditional Variational Autoencoder

CVAE implementado em NumPy, incluindo retropropagação
e otimizador Adam implementados manualmente.

Características:

- Espaço latente de dimensão 4.
- Camada oculta de dimensão 48.
- Condicionamento por temperatura e vento.
- Geração de 24 concentrações horárias.
- Experimentos com penalização temporal.

| Indicador | CVAE original | CVAE temporal |
|---|---:|---:|
| Reconstrução na validação | 0,1022 | 0,0997 |
| Percentil 90 dos picos no teste | 255,88 | 299,36 |

O percentil 90 observado nos dados reais de teste
foi de 334,40 microgramas por metro cúbico.

### Mini Transformer generativo

Modelo de linguagem experimental desenvolvido
para estudar tokenização, embeddings, atenção,
predição de tokens e geração textual.

A geração livre apresentou limitações de coerência,
motivando a implementação de um classificador
de intenções para o chat.

### Transformer classificador

Arquitetura própria desenvolvida em PyTorch:

- 21.737 parâmetros treináveis.
- Duas camadas Transformer Encoder.
- Quatro cabeças de atenção.
- Nove classes de intenção.
- 144 perguntas de treinamento.
- Nove perguntas de validação.
- Nove perguntas reservadas para teste.

| Avaliação | Transformer | Sistema híbrido |
|---|---:|---:|
| Validação | 77,78% | 100% |
| Teste reservado | 44,44% | 77,78% |

O chat combina classificação neural, regras
determinísticas e respostas científicas predefinidas.

Não utiliza modelos de linguagem pré-treinados
nem serviços externos de inteligência artificial.

## MLOps

### Rastreamento de experimentos

O MLflow registra os parâmetros, as métricas
e os artefatos dos experimentos.

O treinamento do Transformer foi monitorado
diretamente. Os experimentos históricos do CVAE
foram registrados retrospectivamente.

### Versionamento de dados

O DVC controla as versões dos dados brutos,
processados e das camadas analíticas.

A recuperação dos dados brutos e do NPZ foi
validada em um ambiente local independente.

### Testes automatizados

| Indicador | Resultado |
|---|---:|
| Testes aprovados | 23 de 23 |
| Falhas | 0 |
| Cobertura dos três módulos Python analisados | 82% |
| Cobertura do servidor FastAPI | 100% |

### Monitoramento operacional

A aplicação utiliza Prometheus e Grafana.

São monitorados:

- Disponibilidade da coleta.
- Requisições HTTP.
- Latência média e percentil 95.
- Erros HTTP.
- Mecanismos de resposta do chat.

Na simulação sequencial realizada:

- 60 requisições processadas.
- 60 respostas HTTP 200.
- Latência média do cliente: 20,11 ms.
- 18 respostas selecionadas pelo Transformer.
- 36 respostas selecionadas por regras locais.
- 6 respostas por limite de domínio.

A detecção de indisponibilidade e recuperação
também foi validada.

## Executar com Docker

Requisitos: Docker Engine e Docker Compose.

Na pasta principal do projeto:

```bash
docker compose -p projeto_final -f docker-compose.aeris.yml up -d --build
```

| Serviço | Endereço |
|---|---|
| AERIS | http://localhost:8002 |
| API | http://localhost:8002/docs |
| Health Check | http://localhost:8002/health |
| Métricas | http://localhost:8002/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

O ambiente Docker de inferência não necessita dos
dados históricos completos.

Em uma instalação nova do Grafana, adicionar uma
fonte de dados Prometheus com a URL:

http://prometheus:9090

Importar o dashboard:

monitoramento/aeris_dashboard_grafana.json

Selecionar a fonte de dados criada durante a importação.

Para interromper o ambiente preservando os volumes:

```bash
docker compose -p projeto_final -f docker-compose.aeris.yml down
```

## Executar localmente

Criar um ambiente virtual com Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instalar o PyTorch para CPU:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
```

Instalar as dependências:

```bash
python -m pip install -r requirements.txt
```

Iniciar a API:

```bash
python -m uvicorn servidor_aeris:app --host 127.0.0.1 --port 8001
```

Acessar http://localhost:8001.

## Recuperar os dados

O armazenamento DVC utilizado no desenvolvimento
é local e não está hospedado publicamente.

Para recuperar os arquivos em outro computador,
é necessário possuir uma cópia do armazenamento
AERIS_dvc_storage e configurar seu caminho:

```bash
dvc remote add --local -d aeris_storage CAMINHO_DO_STORAGE
dvc pull
```

Com os dados disponíveis, executar:

```bash
python pipeline_dados.py
python gerar_manifesto_dados.py
python -m pytest tests -v
```

## MLflow

Para acompanhar novos experimentos de treinamento:

```bash
python mini_transformer/chat/treinar_chat_exp2.py
python registrar_cvae_mlflow.py
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Acessar http://localhost:5000.

Os comandos de treinamento criam novos registros.
Os resultados históricos estão documentados
separadamente no repositório.

## Estrutura do projeto

```text
AERIS/
├── data/
│   ├── raw.dvc
│   ├── processed.dvc
│   ├── silver.dvc
│   └── gold.dvc
├── docs/
├── frontend/
├── mini_transformer/
│   ├── chat/
│   └── experimentos/
├── models/
├── monitoramento/
├── notebook/
├── src/
├── tests/
├── servidor_aeris.py
├── pipeline_dados.py
├── gerar_manifesto_dados.py
├── registrar_cvae_mlflow.py
├── Dockerfile.api
├── docker-compose.aeris.yml
├── requirements-api.txt
├── requirements.txt
└── README.md
```

## Evidências científicas e operacionais

- [Resultados técnicos](docs/resultados_tecnicos.md)
- [Manifesto de dados](docs/manifesto_dados.json)
- [Resultados MLflow](docs/resultados_mlflow.json)
- [Resultados dos testes](docs/resultado_testes_final.xml)
- [Cobertura de testes](docs/cobertura_final.xml)

## Limitações

- Processamento em lote e dados históricos.
- Modelagem restrita a uma estação.
- Conjunto de teste do chat reduzido.
- Generalização limitada do Transformer.
- Probabilidades neurais não calibradas.
- Armazenamento DVC local.
- Monitoramento restrito à API e ao chat.
- Teste operacional sequencial.
- Reprodução integral em outro computador pendente.

Os cenários gerados são sintéticos e não devem
ser interpretados como previsões meteorológicas
ou medições ambientais em tempo real.

## Fonte dos dados

Chen, Song. Beijing Multi-Site Air Quality.
UCI Machine Learning Repository, 2017.

DOI: https://doi.org/10.24432/C5RK5G

Licença dos dados: Creative Commons Attribution 4.0.

## Desenvolvimento acadêmico

Projeto integrador das disciplinas de Big Data,
Redes Neurais e MLOps.

Tecnologia em Inteligência Artificial — PIT.

## Avaliacao espacial do CVAE

O modelo congelado foi avaliado na estacao Changping,
nao utilizada durante o treinamento.

- Periodo: 24/07/2016 a 28/02/2017.
- Dias reais avaliados: 191.
- Cenarios sinteticos gerados: 3056.
- Amostras por dia: 16.
- Indicadores superiores ao baseline: 3 de 6.
- Dias fora das faixas meteorologicas de treino: 0.
- Integridade do modelo confirmada por SHA-256.
- Resultados registrados no MLflow.

O CVAE apresentou melhor representacao das medias
diarias e dos picos tipicos, mas ainda subestima
as variacoes horarias.

Nao foi demonstrada superioridade geral sobre o
baseline historico. A avaliacao espacial utiliza
outra estacao da mesma regiao e base de dados.

[Resultados completos](docs/avaliacao_espacial_cvae.json)

<!-- AERIS-LINGUAGEM-V05 -->

## Geração textual experimental - v05

A AERIS incorpora uma arquitetura neural própria
de geração textual especializada em qualidade do ar,
química atmosférica e inteligência artificial.

| Indicador | Resultado |
|---|---:|
| Conceitos | 48 |
| Perguntas de treinamento | 480 |
| Perguntas de validação | 48 |
| Parâmetros da arquitetura textual | 335.865 |
| Parâmetros dos modelos integrados | 360.802 |
| Acurácia na validação textual | 83,33% |
| Fidelidade canônica | 100% |
| Testes automatizados | 29 aprovados |

A arquitetura combina classificação lexical neural,
política de abstenção e Transformer Decoder treinado
com pesos próprios.

A interface web apresenta simulação ambiental,
comparação de cenários e geração textual.

### Documentação complementar

- [Arquitetura neural](docs/linguagem/ARQUITETURA.md)
- [Histórico experimental](docs/linguagem/EXPERIMENTOS.md)
- [Engenharia de dados](docs/linguagem/DATASET.md)
- [Avaliação e limitações](docs/linguagem/AVALIACAO.md)
- [Reprodutibilidade](docs/linguagem/REPRODUTIBILIDADE.md)

### Limitações

O sistema é experimental e especializado em um domínio
restrito. Não substitui instrumentos de monitoramento,
avaliações profissionais ou previsões meteorológicas.

A revisão humana do corpus e a avaliação independente
da versão ampliada permanecem como trabalhos futuros.

<!-- FIM-AERIS-LINGUAGEM-V05 -->
