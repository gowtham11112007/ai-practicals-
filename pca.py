import numpy as np

# Principal Component Analysis (PCA) for Dimensionality Reduction
# Reducing a 3D dataset to 2D

# Hardcoded dataset: 3 features (marks in Maths, Physics, Chemistry)
X = np.array([
    [85, 80, 78],
    [90, 88, 85],
    [70, 72, 68],
    [60, 65, 62],
    [95, 92, 90],
    [75, 78, 74],
    [55, 58, 54],
    [88, 85, 82],
], dtype=float)

print("PCA - Principal Component Analysis")
print("=====================================")
print(f"Original Data Shape: {X.shape} (8 samples, 3 features)")

# Step 1: Standardize data (zero mean)
mean = np.mean(X, axis=0)
X_centered = X - mean
print(f"\nMean of each feature: {mean}")

# Step 2: Compute covariance matrix
cov_matrix = np.cov(X_centered.T)
print(f"\nCovariance Matrix:\n{cov_matrix}")

# Step 3: Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
print(f"\nEigenvalues : {eigenvalues}")

# Step 4: Sort eigenvectors by decreasing eigenvalues
sorted_idx   = np.argsort(eigenvalues)[::-1]
eigenvalues  = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

# Step 5: Select top 2 principal components
top2_components = eigenvectors[:, :2]
print(f"\nTop 2 Principal Components (Eigenvectors):\n{top2_components}")

# Step 6: Project data onto 2D
X_reduced = np.dot(X_centered, top2_components)
print(f"\nReduced Data Shape: {X_reduced.shape} (8 samples, 2 components)")
print("\nProjected Data (2D):")
for i, row in enumerate(X_reduced):
    print(f"  Sample {i+1}: PC1={row[0]:.4f}, PC2={row[1]:.4f}")

# Variance explained
total_variance    = np.sum(eigenvalues)
variance_explained= eigenvalues[:2] / total_variance * 100
print(f"\nVariance Explained: PC1={variance_explained[0]:.2f}%, PC2={variance_explained[1]:.2f}%")
print(f"Total Variance Retained: {sum(variance_explained):.2f}%")
