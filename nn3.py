import numpy as np
import matplotlib.pyplot as plt

# XOR input and target dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    return a * (1 - a)

# Initialize weights and biases for a 2-4-1 network
np.random.seed(42)
W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 10000
losses = []

# Training loop: forward pass, loss, and backpropagation
for _ in range(epochs):
    a1 = sigmoid(X @ W1 + b1)
    y_pred = sigmoid(a1 @ W2 + b2)

    error = y - y_pred
    losses.append(np.mean(error ** 2))

    d_out = error * sigmoid_derivative(y_pred)
    d_hidden = (d_out @ W2.T) * sigmoid_derivative(a1)

    W2 += a1.T @ d_out * learning_rate
    b2 += np.sum(d_out, axis=0, keepdims=True) * learning_rate
    W1 += X.T @ d_hidden * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

# Test the trained network
predicted = (y_pred >= 0.5).astype(int)
print("Initial MSE:", round(losses[0], 4), "| Final MSE:", round(losses[-1], 4))
print("Output probabilities:", y_pred.ravel().round(4))
print("Predicted:", predicted.ravel())
print("Actual   :", y.ravel())

# Plot training loss curve
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Training Loss of the ANN (XOR)")
plt.grid(True)
plt.show()
