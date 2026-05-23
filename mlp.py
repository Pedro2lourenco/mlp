import numpy as np


def softmax(logits):

    return np.exp(logits - np.max(logits,axis=-1, keepdims=True))/np.sum(np.exp(logits - np.max(logits,axis=-1, keepdims=True)),axis=-1, keepdims=True)

def ReLu(x):
    return np.maximum(0,x)

def fowrd_pass(X,W_1,b_1,W_2,b_2):

    z1 = np.dot(X,W_1) + b_1
    h1 = ReLu(z1)

    z2 = np.dot(h1,W_2) + b_2
    h2 = softmax(z2)

    return h2

def cross_entropy(p,ytrue):

    P_clip = np.clip(p,1e-5,1.0 - 1e-5)

    loss = -np.sum(ytrue*np.log(P_clip),axis=-1)

    return np.mean(loss)

# Gabarito (Alvos): Amostra 1 é Obesa [0, 1] | Amostra 2 é Não Obesa [1, 0]
yreal = np.array([[0.0, 1.0],[1.0, 0.0]])

np.random.seed(42)

#(Altura, Peso, IMC) -> 5 neur -> 2 classes

in_size = 3
hidden = 5
out = 2

W1 = np.random.randn(in_size,hidden)*.01
b1 = np.zeros((1,hidden))

W2 = np.random.randn(hidden,out)*.01
b2 = np.zeros((1,out))

# Matriz de características
data = np.array([[1.76,98,31.6],[1.8,75.,23.1]])

proba = fowrd_pass(data,W1,b1,W2,b2)

final_loss = cross_entropy(proba,yreal)

print(f"1: Saudavel = {proba[0][0]*100:.2f}% | Obesa = {proba[0][1]*100:.2f}%")
print(f"2: Saudável = {proba[1][0]*100:.2f}% | Obesa = {proba[1][1]*100:.2f}%")
print(f"Loss: {final_loss}")

