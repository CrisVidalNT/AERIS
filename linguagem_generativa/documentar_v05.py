from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs/linguagem"

DOCS.mkdir(parents=True, exist_ok=True)

documentos = {

"ARQUITETURA.md": """
# AERIS - Arquitetura neural

## Objetivo

Sistema experimental de inteligência artificial aplicado
à qualidade do ar, com modelos próprios e sem utilização
de modelos externos pré-treinados.

## Componentes selecionados

| Componente | Parâmetros |
|---|---:|
| CVAE ambiental | 3.200 |
| Transformer Encoder do chat | 21.737 |
| Classificador lexical v05 | 201.648 |
| Transformer Decoder v05 | 134.217 |
| Total | 360.802 |

Os componentes foram treinados separadamente.

## CVAE ambiental

Modelo variacional condicionado à temperatura e à
velocidade do vento.

- Espaço latente de quatro dimensões.
- Camada oculta com 48 neurônios.
- Ativação tanh.
- Saída com 24 concentrações horárias de PM2,5.
- Regularização KL e penalização temporal.

A saída representa cenários sintéticos condicionados,
não medições reais ou previsões meteorológicas.

## Transformer Encoder

Modelo de classificação de intenções do chat original.

- Embedding de 32 dimensões.
- Quatro cabeças de atenção.
- Dois blocos Transformer.
- Nove classes de intenção.

O chat original utiliza classificação, regras e
respostas previamente elaboradas.

## Classificador lexical v05

Representação TF-IDF baseada em palavras, bigramas
e n-grams de caracteres.

A classificação utiliza uma camada neural linear
com 48 classes conceituais.

O treinamento utiliza AdamW, entropia cruzada,
label smoothing e ponderação das classes.

## Transformer Decoder v05

- Embedding de 64 dimensões.
- Quatro cabeças de atenção.
- Dois blocos Transformer.
- Dimensão de cada cabeça: 16.
- Tokenização híbrida de palavras e caracteres.
- Geração autorregressiva.
- Condicionamento por token conceitual.
- Inicialização aleatória dos pesos.

### Atenção causal

Atenção(Q,K,V) = softmax(QK^T / sqrt(d_k) + M)V

A matriz M impede o acesso às posições futuras.

Q, K e V são projeções aprendidas da representação
contextual dos tokens.

### Aprendizagem

A saída do modelo contém logits sobre o vocabulário.
A entropia cruzada quantifica o erro da previsão.

A retropropagação calcula os gradientes da perda.
O otimizador AdamW atualiza os parâmetros.

As posições de preenchimento dos alvos são excluídas
do cálculo da perda.

### Inferência

Pergunta -> TF-IDF -> classificador -> abstenção
-> token conceitual -> Decoder -> resposta.

O Decoder gera os tokens sequencialmente até EOS
ou até atingir o limite de contexto.

Na versão v05, o Decoder recebe somente o conceito.
Portanto, sua geração é restrita aos conhecimentos
canônicos aprendidos e não possui memória conversacional.
""",

"EXPERIMENTOS.md": """
# Histórico experimental da AERIS

## Evolução

| Experimento | Respostas exatas na validação |
|---|---:|
| Treinamento misto | 0/24 |
| Alinhamento do prompt | 7/24 |
| Tokenização híbrida | 9/24 |
| Aprendizagem conceitual | 19/24 |
| Pooling contextual | 9/24 |
| Classificador lexical + Decoder | 22/24 |
| Decoder condicionado especializado | 22/24 |
| Arquitetura ampliada v05 | 40/48 |

As comparações são exploratórias. Os experimentos
utilizaram diferentes arquiteturas, tokenizações,
configurações e versões do corpus.

## Modelo selecionado

Gold v05, lote 02:

- 48 conceitos.
- 480 perguntas de treinamento.
- 48 perguntas de validação.
- 40 respostas exatas na validação.
- 20/24 acertos nos conceitos antigos.
- 20/24 acertos nos conceitos novos.
- 48/48 respostas canônicas reconstruídas.
- Melhor passo do Decoder: 250.
- Tempo total de treinamento: 125,12 segundos.

## Interpretação

A expansão dobrou o número de conceitos.

A redução da acurácia nos conceitos antigos indica
que a expansão do domínio também introduziu novas
dificuldades de classificação.

A fidelidade canônica mede reconstrução de conteúdo
aprendido, e não generalização independente.

## Rastreabilidade

Os experimentos foram registrados no MLflow.
Os checkpoints foram versionados no DVC.

Experimentos principais:

- AERIS_Transformer_Generativo
- AERIS_Arquitetura_Combinada
- AERIS_Avaliacao_Abstencao
- AERIS_Decoder_Condicionado
- AERIS_Conhecimento_Ampliado_V05
- AERIS_V05_Avaliacao_Abstencao

Os modelos não selecionados foram preservados para
análise científica e comparação posterior.
""",

"DATASET.md": """
# Engenharia de dados textuais

## Arquitetura dos dados

Bronze: registros de origem, textos, referências
e materiais científicos.

Silver: extração, limpeza, normalização,
auditoria e organização conceitual.

Gold: conjuntos instrucionais consolidados,
separados para treinamento e avaliação.

## Evolução do corpus

| Versão | Exemplos instrucionais de treino |
|---|---:|
| Gold v01 | 24 |
| Gold v02 | 96 |
| Gold v03 | 288 |
| Gold v05 lote 01 | 384 |
| Gold v05 lote 02 | 480 |

A Gold v04 foi criada exclusivamente para avaliação,
com 12 perguntas externas de calibração, 24 perguntas
internas de teste e 12 perguntas externas de teste.

## Domínio científico

A Gold v05 incorpora conceitos relacionados a:

- Material particulado atmosférico.
- Fontes de emissão.
- Química atmosférica.
- Meteorologia e dispersão.
- Saúde e exposição.
- Monitoramento ambiental.
- Redes neurais e funcionamento da AERIS.

Os dois novos lotes possuem 15 referências técnicas
institucionais catalogadas, incluindo EPA e NOAA.

## Controle de qualidade

- Normalização Unicode.
- Deduplicação de perguntas normalizadas.
- Identificação de grupos semânticos.
- Consistência das respostas canônicas.
- Manifestos de integridade SHA-256.
- Versionamento DVC.

## Limitações

As perguntas instrucionais são sintéticas e foram
elaboradas com assistência de IA.

As respostas novas são sínteses fundamentadas em
fontes técnicas e ainda requerem revisão humana.

A deduplicação textual não garante independência
semântica entre perguntas.

Os documentos científicos brutos permanecem locais
até a verificação das condições de licenciamento.

Os materiais de origem não versionados publicamente
constituem uma limitação de reprodutibilidade integral.
""",

"AVALIACAO.md": """
# Avaliação da arquitetura generativa

## Validação v05

- Total: 48 perguntas.
- Respostas exatas: 40.
- Acurácia: 83,33%.
- Fidelidade canônica: 48/48.

## Política de abstenção

A margem é calculada pela diferença entre as duas
maiores pontuações softmax do classificador.

margem = p1 - p2

A política v05 utiliza:

- Pontuação mínima: 0,00.
- Margem mínima: 0,45.

Os limites foram selecionados com 48 perguntas de
validação e 12 perguntas externas de calibração.

Foram liberadas 25 respostas corretas na calibração,
sem aceitação de respostas incorretas ou externas.

As pontuações softmax não constituem probabilidades
calibradas de correção factual.

## Regressão histórica v04

| Métrica | Resultado |
|---|---:|
| Perguntas internas | 24 |
| Respostas liberadas | 13 |
| Respostas exatas liberadas | 12 |
| Respostas não exatas liberadas | 1 |
| Abstenções internas | 11 |
| Cobertura | 54,17% |
| Acurácia seletiva | 92,31% |
| Perguntas externas rejeitadas | 12/12 |

A v04 já havia sido utilizada em avaliações anteriores.
Sua reutilização caracteriza regressão histórica,
não um novo teste independente de generalização.

## Avaliação operacional

- 29 testes automatizados aprovados.
- API executada em contêiner Docker.
- Prometheus e Grafana operacionais.
- Latência HTTP média observada: 184,09 ms,
  em uma janela de cinco minutos.

Na captura do Grafana foram registrados 15 resultados
gerados, cinco abstenções e zero falhas internas.

Esses indicadores são observações operacionais,
não métricas de qualidade científica das respostas.

## Trabalhos futuros

- Revisão humana independente do corpus.
- Avaliação com perguntas inéditas.
- Análise semântica das respostas não exatas.
- Melhor cobertura sem aumento excessivo de erros.
- Expansão do conhecimento.
- Avaliação sob diferentes condições de carga.
""",

"REPRODUTIBILIDADE.md": """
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
"""
}

for nome, conteudo in documentos.items():

    caminho = DOCS / nome

    if caminho.exists():
        print("Preservado:", nome)
        continue

    caminho.write_text(
        conteudo.strip() + "\n",
        encoding="utf-8"
    )

    print("Criado:", nome)

# Preservar o README original.

readme = RAIZ / "README.md"

texto = readme.read_text(encoding="utf-8-sig")

marcador = "<!-- AERIS-LINGUAGEM-V05 -->"

secao = """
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
"""

if marcador not in texto:

    readme.write_text(
        texto.rstrip() + "\n\n" + secao.strip() + "\n",
        encoding="utf-8"
    )

    print("README atualizado sem remover o conteudo anterior.")

else:

    print("README ja atualizado.")

print("DOCUMENTACAO CONCLUIDA.")
