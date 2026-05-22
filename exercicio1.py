#Exercício 1 – Perceptron com 8 entradas
import numpy as np

# Função de ativação degrau
def ativacao(x):
    return 1 if x >= 0 else 0

# Converte um número para vetor de 8 bits
def numero_para_bits(numero):
    return [int(bit) for bit in format(numero, '08b')]

# Dados de treinamento
X = []
y = []

for numero in range(256):
    X.append(numero_para_bits(numero))

    # Classe 1 se >= 128
    if numero >= 128:
        y.append(1)
    else:
        y.append(0)

X = np.array(X)
y = np.array(y)

# Inicialização dos pesos
np.random.seed(42)
pesos = np.random.rand(8)
bias = np.random.rand()

taxa_aprendizado = 0.1
epocas = 50

# Treinamento
for epoca in range(epocas):

    erro_total = 0

    for xi, alvo in zip(X, y):

        soma = np.dot(xi, pesos) + bias
        saida = ativacao(soma)

        erro = alvo - saida

        pesos += taxa_aprendizado * erro * xi
        bias += taxa_aprendizado * erro

        erro_total += abs(erro)

    print(f"Época {epoca+1}: erro = {erro_total}")

    if erro_total == 0:
        print("Treinamento concluído!")
        break

# Teste
teste = 200

entrada = numero_para_bits(teste)

resultado = ativacao(np.dot(entrada, pesos) + bias)

print("\nNúmero:", teste)
print("Bits:", entrada)
print("Classe prevista:", resultado)