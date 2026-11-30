import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def tanh(x):
    return np.tanh(x)

# Generate input range from -10 to 10
x = np.linspace(-10, 10, 400)
y_sigmoid = sigmoid(x)
y_relu = relu(x)
y_tanh = tanh(x)

# Print sample values for quick comparison
sample = np.array([-5, 0, 5])
print("x      :", sample)
print("Sigmoid:", np.round(sigmoid(sample), 4))
print("ReLU   :", relu(sample))
print("Tanh   :", np.round(tanh(sample), 4))

# Plot all three activation functions
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(x, y_sigmoid, color="blue")
plt.title("Sigmoid: (0, 1)")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(x, y_relu, color="green")
plt.title("ReLU: [0, inf)")
plt.xlabel("x")
plt.grid(True)

plt.subplot(1, 3, 3)
plt.plot(x, y_tanh, color="red")
plt.title("Tanh: (-1, 1)")
plt.xlabel("x")
plt.grid(True)

plt.tight_layout()
plt.show()
