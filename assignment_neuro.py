import numpy as np

def tanh(x):
    return np.tanh(x)


input_size = 3
hidden_size = 4
output_size = 1


w1 = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
w2 = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))


b1 = 0.5
b2 = 0.7

X = np.array([[0.1, 0.2, 0.3]])


z1 = np.dot(X, w1) + b1
a1 = tanh(z1)


z2 = np.dot(a1, w2) + b2
output = tanh(z2)


print("--- Network Output ---")
print(output)