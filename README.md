# MLP Forward Pass e Cross-Entropy Loss em NumPy

Este repositório contém a implementação do fluxo de propagação para frente (*forward pass*) e o cálculo de perda de um Perceptron Multicamada (MLP) construído do zero utilizando apenas a biblioteca NumPy.

O objetivo do projeto é demonstrar de forma didática os conceitos matemáticos essenciais de redes neurais, com foco na estabilidade numérica de funções de ativação e de custo.

---

## Estrutura da Rede Neural

O modelo possui uma arquitetura de três camadas projetada para problemas de classificação multiclasse (neste exemplo, configurada para classificação binária):

* **Camada de Entrada (Input Layer):** Recebe o vetor de atributos brutos. No script de teste, processa dados fictícios bidimensionais (lote/batch) com 3 atributos por amostra.
* **Camada Oculta (Hidden Layer):** Composta por 5 neurônios que utilizam a função de ativação linear retificada (ReLU) para introduzir não-linearidade ao sistema.
* **Camada de Saída (Output Layer):** Composta por 2 neurônios que utilizam a função Softmax para transformar os scores brutos (logits) em uma distribuição de probabilidade por linha.

---

## Componentes Implementados

### 1. Funções de Ativação

* **Softmax com Estabilidade Numérica:** Trata o problema de estouro de memória (overflow) subtraindo o valor máximo dos logits em cada amostra antes da exponenciação. A operação é parametrizada para manter as dimensões e realizar a soma no eixo correto das classes.
* **ReLU (Rectified Linear Unit):** Aplica o limiar matemático que zera qualquer ativação negativa vindas do produto escalar da primeira camada.

### 2. Fluxo de Propagação (Forward Pass)

Realiza as transformações lineares (multiplicação de matrizes via produto escalar e adição de bias) combinadas com as ativações não-lineares de forma encadeada, mapeando os dados de entrada até as previsões finais.

### 3. Função de Custo (Categorical Cross-Entropy Loss)

Avalia a discrepância entre as probabilidades preditas pela Softmax e os rótulos reais configurados em codificação One-Hot. Inclui um mecanismo de estabilização numérica (clipping) para evitar indefinições matemáticas causadas pelo cálculo do logaritmo de zero.

