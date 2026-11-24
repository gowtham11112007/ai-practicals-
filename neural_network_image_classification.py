import numpy as np

# Simple neural network for image classification using numpy
# Simulates classifying 4x4 pixel images into 2 categories: 0 (dark) or 1 (bright)

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Generate simple "image" dataset
# Each sample is a flattened 4x4 image (16 pixels), label 0=dark, 1=bright
np.random.seed(42)
X = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # all dark -> 0
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # all bright -> 1
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],  # half-half -> 1
    [1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1],  # checkerboard -> 0
], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

# Network architecture: 16 -> 8 -> 1
input_size  = 16
hidden_size = 8
output_size = 1

# Initialize weights
W1 = np.random.uniform(size=(input_size, hidden_size))
b1 = np.zeros((1, hidden_size))
W2 = np.random.uniform(size=(hidden_size, output_size))
b2 = np.zeros((1, output_size))

learning_rate = 0.1
epochs = 1000

# Training loop
for epoch in range(epochs):
    # Forward pass
    hidden_input  = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)
    final_input   = np.dot(hidden_output, W2) + b2
    predicted     = sigmoid(final_input)

    # Backpropagation
    error       = y - predicted
    d_output    = error * sigmoid_derivative(predicted)
    error_hidden= d_output.dot(W2.T)
    d_hidden    = error_hidden * sigmoid_derivative(hidden_output)

    # Update weights
    W2 += hidden_output.T.dot(d_output) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    W1 += X.T.dot(d_hidden) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

print("Neural Network for Image Classification")
print("=========================================")
print(f"Training complete after {epochs} epochs")
print("\nResults:")
labels = ['Dark Image', 'Bright Image', 'Half-Bright Image', 'Checkerboard Image']
for i in range(len(X)):
    pred_class = 1 if predicted[i][0] >= 0.5 else 0
    print(f"  {labels[i]}: Predicted={pred_class} (raw={predicted[i][0]:.4f}) | Actual={int(y[i][0])}")
