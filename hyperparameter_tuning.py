import numpy as np

# Hyperparameter Tuning using Grid Search
# Tuning learning rate and number of epochs for a simple linear model

# Simple dataset: y = 2x + 3
np.random.seed(42)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
y = 2 * X + 3 + np.random.normal(0, 0.5, len(X))  # with small noise

def train_linear_model(X, y, learning_rate, epochs):
    w = 0.0
    b = 0.0
    n = len(X)
    for _ in range(epochs):
        y_pred = w * X + b
        error  = y_pred - y
        dw = (2/n) * np.dot(error, X)
        db = (2/n) * np.sum(error)
        w -= learning_rate * dw
        b -= learning_rate * db
    # Compute final MSE
    mse = np.mean((w * X + b - y) ** 2)
    return w, b, mse

# Hyperparameter grid
learning_rates = [0.001, 0.01, 0.05, 0.1]
epoch_values   = [100, 500, 1000]

print("Hyperparameter Tuning - Grid Search")
print("=====================================")
print("Dataset: y = 2x + 3 (true values)\n")
print(f"{'Learning Rate':<18} {'Epochs':<10} {'w (true=2)':<15} {'b (true=3)':<15} {'MSE'}")
print("-" * 70)

best_mse    = float('inf')
best_params = {}

for lr in learning_rates:
    for ep in epoch_values:
        w, b, mse = train_linear_model(X, y, lr, ep)
        print(f"{lr:<18} {ep:<10} {w:<15.4f} {b:<15.4f} {mse:.6f}")
        if mse < best_mse:
            best_mse    = mse
            best_params = {'learning_rate': lr, 'epochs': ep, 'w': w, 'b': b}

print("\nBest Hyperparameters Found:")
print(f"  Learning Rate : {best_params['learning_rate']}")
print(f"  Epochs        : {best_params['epochs']}")
print(f"  Learned w     : {best_params['w']:.4f} (true = 2)")
print(f"  Learned b     : {best_params['b']:.4f} (true = 3)")
print(f"  Best MSE      : {best_mse:.6f}")
