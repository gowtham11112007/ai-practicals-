import numpy as np

# Hardcoded dataset: house size (sq ft) vs price (in lakhs)
X = np.array([600, 800, 1000, 1200, 1500, 1800, 2000, 2500])
y = np.array([20, 28, 35, 42, 55, 65, 72, 90])

# Calculate mean of X and y
mean_x = np.mean(X)
mean_y = np.mean(y)

# Calculate slope (m) and intercept (b)
numerator = np.sum((X - mean_x) * (y - mean_y))
denominator = np.sum((X - mean_x) ** 2)
m = numerator / denominator
b = mean_y - m * mean_x

print("Linear Regression Model")
print("========================")
print(f"Slope (m): {m:.4f}")
print(f"Intercept (b): {b:.4f}")

# Predicting
test_size = 1600
predicted_price = m * test_size + b
print(f"\nPredicted price for {test_size} sq ft house: {predicted_price:.2f} lakhs")

# Show predictions vs actual
print("\nActual vs Predicted:")
for size, actual in zip(X, y):
    pred = m * size + b
    print(f"  Size: {size} sq ft | Actual: {actual} | Predicted: {pred:.2f}")
