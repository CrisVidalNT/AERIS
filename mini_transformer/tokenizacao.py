
import torch

# Texto de exemplo relacionado à AERIS
texto = "A AERIS gera cenários de PM2,5 usando temperatura e vento."

# Criar um vocabulário de caracteres únicos
caracteres = sorted(set(texto))

# Converter caracteres em identificadores numéricos
char_para_id = {char: i for i, char in enumerate(caracteres)}
id_para_char = {i: char for char, i in char_para_id.items()}

# Função para transformar texto em números
def codificar(frase):
    return [char_para_id[char] for char in frase]

# Função para transformar números em texto
def decodificar(ids):
    return "".join(id_para_char[i] for i in ids)

# Testar o tokenizador
entrada = "AERIS"

tokens = torch.tensor(codificar(entrada), dtype=torch.long)

print("Texto original:", entrada)
print("Tokens:", tokens)
print("Texto reconstruído:", decodificar(tokens.tolist()))
print("Tamanho do vocabulário:", len(caracteres))
