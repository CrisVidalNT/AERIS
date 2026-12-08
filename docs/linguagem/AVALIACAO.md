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
