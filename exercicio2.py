#Tabela XOR:
#| x1 | x2 | saída |
#| -- | -- | ----- |
#| 0  | 0  | 0     |
#| 0  | 1  | 1     |
#| 1  | 0  | 1     |
#| 1  | 1  | 0     |

#(0,1)  -> Classe 1
#(1,0)  -> Classe 1

#(0,0)  -> Classe 0
#(1,1)  -> Classe 0

#Exercício 2 – RNA usando biblioteca Python

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Converte para bits
def numero_para_bits(numero):
    return [int(bit) for bit in format(numero, '08b')]

X = []
y = []

for numero in range(256):

    X.append(numero_para_bits(numero))

    if numero >= 128:
        y.append(1)
    else:
        y.append(0)

X = np.array(X)
y = np.array(y)

# Rede Neural
modelo = Sequential([
    Dense(8, activation='relu', input_shape=(8,)),
    Dense(1, activation='sigmoid')
])

modelo.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

modelo.fit(X, y, epochs=50, verbose=1)

# Teste
teste = np.array([numero_para_bits(200)])

resultado = modelo.predict(teste)

print("Probabilidade:", resultado[0][0])

if resultado[0][0] >= 0.5:
    print("Classe 1")
else:
    print("Classe 0")