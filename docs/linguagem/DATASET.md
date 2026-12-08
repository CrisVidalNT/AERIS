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
