from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil

RAIZ = Path(__file__).resolve().parents[1]
ORIGEM = RAIZ / "mini_transformer"
BRONZE = RAIZ / "data" / "linguagem" / "bronze" / "historico"

BRONZE.mkdir(parents=True, exist_ok=True)


def calcular_hash(caminho):
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def inspecionar_arquivo(caminho):
    texto = caminho.read_text(encoding="utf-8-sig")

    linhas = [
        linha.strip()
        for linha in texto.splitlines()
        if linha.strip()
    ]

    return {
        "arquivo": caminho.name,
        "origem": caminho.relative_to(RAIZ).as_posix(),
        "tamanho_bytes": caminho.stat().st_size,
        "quantidade_linhas": len(linhas),
        "caracteres_texto": len(texto),
        "sha256": calcular_hash(caminho)
    }


arquivos = [
    {
        "nome": "corpus_ambiental.txt",
        "treino_historico": 24,
        "validacao_historica": 6
    },
    {
        "nome": "corpus_adicional.txt",
        "treino_historico": 28,
        "validacao_historica": 0
    }
]

manifesto = {
    "projeto": "AERIS",
    "dominio": "Linguagem generativa ambiental",
    "camada": "Bronze",
    "data_ingestao": datetime.now(timezone.utc).isoformat(),
    "arquivos": []
}

print("\n--- INGESTAO BRONZE AERIS ---")

for registro in arquivos:
    origem = ORIGEM / registro["nome"]
    destino = BRONZE / registro["nome"]

    metadados = inspecionar_arquivo(origem)

    esperado = (
        registro["treino_historico"]
        + registro["validacao_historica"]
    )

    if metadados["quantidade_linhas"] != esperado:
        raise ValueError(
            f"Quantidade inesperada de linhas: {origem.name}"
        )

    if destino.exists():
        if calcular_hash(destino) != metadados["sha256"]:
            raise RuntimeError(
                f"Arquivo Bronze alterado: {destino.name}"
            )
    else:
        shutil.copy2(origem, destino)

    integridade = (
        calcular_hash(origem) == calcular_hash(destino)
    )

    if not integridade:
        raise RuntimeError("Falha de integridade.")

    metadados.update({
        "destino": destino.relative_to(RAIZ).as_posix(),
        "treino_historico": registro["treino_historico"],
        "validacao_historica": registro["validacao_historica"],
        "integridade_verificada": integridade,
        "procedencia": "Corpus historico da AERIS",
        "licenca": "Pendente de documentacao"
    })

    manifesto["arquivos"].append(metadados)

    print(f"\nArquivo: {origem.name}")
    print(f"Linhas: {metadados['quantidade_linhas']}")
    print(f"Bytes: {metadados['tamanho_bytes']}")
    print(f"SHA-256: {metadados['sha256']}")
    print(f"Integridade: {integridade}")


teste = ORIGEM / "corpus_teste.txt"

manifesto["teste_historico"] = {
    **inspecionar_arquivo(teste),
    "incluido_na_ingestao": False,
    "permitido_para_treinamento": False
}

manifesto["total_linhas_ingeridas"] = sum(
    item["quantidade_linhas"]
    for item in manifesto["arquivos"]
)

manifesto["total_bytes_ingeridos"] = sum(
    item["tamanho_bytes"]
    for item in manifesto["arquivos"]
)

caminho_manifesto = BRONZE / "manifesto.json"

caminho_manifesto.write_text(
    json.dumps(manifesto, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n--- INGESTAO FINALIZADA ---")
print("Total de linhas:", manifesto["total_linhas_ingeridas"])
print("Total de bytes:", manifesto["total_bytes_ingeridos"])
print("Teste historico preservado: SIM")
print("Manifesto:", caminho_manifesto)
