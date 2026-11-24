import numpy as np

# Support Vector Machine (SVM) for binary classification
# Implemented from scratch using gradient descent

# Hardcoded linearly separable dataset
# Features: [height(cm), weight(kg)], Label: 1=Male, -1=Female
X = np.array([
    [175, 75], [180, 85], [170, 70], [185, 90], [178, 80],  # Male
    [160, 55], [155, 50], [162, 58], [158, 52], [165, 60],  # Female
], dtype=float)
y = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1], dtype=float)

# Normalize features
X = (X - X.mean(axis=0)) / X.std(axis=0)

# SVM hyperparameters
learning_rate = 0.001
lambda_param  = 0.01
epochs        = 1000

# Initialize weights and bias
w = np.zeros(X.shape[1])
b = 0

# Training using Hinge Loss + Gradient Descent
for epoch in range(epochs):
    for i, xi in enumerate(X):
        condition = y[i] * (np.dot(xi, w) - b) >= 1
        if condition:
            w -= learning_rate * (2 * lambda_param * w)
        else:
            w -= learning_rate * (2 * lambda_param * w - np.dot(xi, y[i]))
            b -= learning_rate * y[i]

def predict(X, w, b):
    return np.sign(np.dot(X, w) - b)

predictions = predict(X, w, b)

print("Support Vector Machine (SVM) - Binary Classification")
print("======================================================")
print("Labels: 1 = Male, -1 = Female")
print(f"\nLearned weights: {w}")
print(f"Learned bias   : {b:.4f}")
print("\nPredictions:")
labels_actual = ['Male','Male','Male','Male','Male','Female','Female','Female','Female','Female']
for i in range(len(X)):
    pred_label = 'Male' if predictions[i] == 1 else 'Female'
    print(f"  Sample {i+1}: Actual={labels_actual[i]:6s} | Predicted={pred_label}")

accuracy = np.mean(predictions == y) * 100
print(f"\nAccuracy: {accuracy:.1f}%")
