import math
import random

# K-Means Clustering from scratch
# Grouping students by marks in Maths and Science

# Dataset: [Maths, Science]
data = [
    [85, 90], [80, 88], [78, 82], [90, 92], [88, 85],  # Group A (high scorers)
    [50, 48], [55, 52], [45, 50], [60, 55], [52, 48],  # Group B (average)
    [20, 22], [25, 18], [15, 20], [30, 25], [22, 24],  # Group C (low scorers)
]

K = 3  # Number of clusters

def distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def assign_clusters(data, centroids):
    clusters = [[] for _ in range(K)]
    assignments = []
    for point in data:
        dists = [distance(point, c) for c in centroids]
        closest = dists.index(min(dists))
        clusters[closest].append(point)
        assignments.append(closest)
    return clusters, assignments

def compute_centroids(clusters):
    new_centroids = []
    for cluster in clusters:
        if cluster:
            cx = sum(p[0] for p in cluster) / len(cluster)
            cy = sum(p[1] for p in cluster) / len(cluster)
            new_centroids.append([cx, cy])
        else:
            new_centroids.append([random.uniform(0,100), random.uniform(0,100)])
    return new_centroids

# Initialize centroids randomly from data
random.seed(42)
centroids = random.sample(data, K)

print("K-Means Clustering")
print("===================")
print(f"Number of clusters: {K}")

for iteration in range(10):
    clusters, assignments = assign_clusters(data, centroids)
    new_centroids = compute_centroids(clusters)
    if new_centroids == centroids:
        print(f"Converged at iteration {iteration+1}")
        break
    centroids = new_centroids

print(f"\nFinal Centroids:")
for i, c in enumerate(centroids):
    print(f"  Cluster {i+1}: Maths={c[0]:.2f}, Science={c[1]:.2f}")

print("\nData Point Assignments:")
for i, (point, cluster) in enumerate(zip(data, assignments)):
    print(f"  Student {i+1}: Maths={point[0]}, Science={point[1]} --> Cluster {cluster+1}")
