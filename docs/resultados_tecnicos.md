# AERIS 2.0 — Resultados técnicos

## 1. Big Data

- Fonte: Beijing Multi-Site Air Quality — UCI.
- Licença: CC BY 4.0.
- Bronze: 420.768 registros de 12 estações.
- Estação utilizada: Aotizhongxin.
- Silver: 34.119 registros válidos.
- Registros removidos: 945.
- Gold: 1.255 dias completos.
- Treinamento: 878 dias.
- Validação: 188 dias.
- Teste: 189 dias.
- Formatos: CSV, Parquet e NPZ.
- Equivalência entre Gold e os dados originais do CVAE confirmada.
- Manifesto automatizado com hashes SHA-256.

## 2. Redes Neurais

### CVAE

- Implementação própria em NumPy.
- Retropropagação e otimizador Adam implementados manualmente.
- Dimensão latente: 4.
- Geração de cenários de PM2,5 para 24 horas.
- Condicionamento por temperatura e velocidade do vento.
- Comparação experimental entre lambda temporal 0 e 3.
- Reconstrução na validação: 0,1022 e 0,0997, respectivamente.

### Transformer classificador

- Arquitetura própria implementada em PyTorch.
- 21.737 parâmetros treináveis.
- Duas camadas e quatro cabeças de atenção.
- 144 perguntas de treinamento.
- Nove perguntas de validação.
- Nove perguntas reservadas para teste.
- Melhor checkpoint: época 23.
- Acurácia neural na validação: 77,78%.
- Acurácia neural no teste: 44,44%.
- Acurácia híbrida no teste: 77,78%.
- Limiar de confiança: 70%.
- Nenhum modelo de linguagem externo utilizado.

## 3. MLOps

### MLflow

- Rastreamento do treinamento do Transformer.
- Registro de hiperparâmetros, métricas e artefatos.
- Registro retrospectivo dos experimentos do CVAE.
- Verificação de integridade do checkpoint por SHA-256.
- Evidências exportadas em docs/resultados_mlflow.json.

### DVC

- Versionamento dos dados Bronze, Silver, Gold e NPZ.
- Armazenamento local configurado.
- Sincronização com dvc push.
- Recuperação validada com dvc pull para dados brutos e NPZ.
- Integridade do NPZ recuperado confirmada por SHA-256.

### Testes automatizados

- Total: 23 testes.
- Aprovados: 23.
- Falhas: 0.
- Avisos: 1.
- Tempo de execução observado: 13,19 segundos.
- Cobertura dos três módulos Python de produção: 82%.
- Cobertura do servidor FastAPI: 100%.

### Monitoramento operacional

- Prometheus com coleta a cada cinco segundos.
- Dashboard personalizado no Grafana.
- Simulação sequencial de 60 requisições.
- Respostas HTTP 200: 60.
- Latência média medida pelo cliente: 20,11 ms.
- Respostas via Transformer: 18.
- Respostas via regras locais: 36.
- Respostas por limite de domínio: 6.
- Detecção de indisponibilidade e recuperação confirmada.

### Docker

- Imagem: aeris-api:2.0.
- Python 3.13.
- PyTorch CPU.
- Health Check aprovado.
- Inferência do Transformer validada no container.
- Docker Compose integrado com AERIS, Prometheus e Grafana.

## 4. Limitações científicas e operacionais

- Dados históricos de volume moderado.
- Processamento em lote, sem streaming.
- Modelagem restrita a uma estação.
- Generalização limitada do Transformer.
- Conjunto de teste do chat reduzido.
- Probabilidades neurais não calibradas.
- Cenários sintéticos não equivalem a previsões exatas.
- Registro retrospectivo dos experimentos do CVAE.
- Armazenamento DVC local.
- Simulação operacional sequencial, sem carga concorrente.
- Monitoramento da API não mede a geração do CVAE no navegador.
- Cobertura de testes restrita aos módulos Python analisados.
- Reprodução integral em outro computador ainda não validada.

## 5. Evidências complementares

- docs/manifesto_dados.json
- docs/resultados_mlflow.json
- docs/cobertura_final.xml
- docs/resultado_testes_final.xml
- monitoramento/aeris_dashboard_grafana.json
- notebook/
- tests/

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

[Resultados completos](avaliacao_espacial_cvae.json)
