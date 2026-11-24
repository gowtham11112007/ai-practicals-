import math

# Hardcoded dataset: [feature1, feature2, label]
# Classifying fruits based on weight(g) and size(cm)
dataset = [
    [150, 7, 'Apple'],
    [170, 7, 'Apple'],
    [140, 6, 'Apple'],
    [130, 6, 'Apple'],
    [100, 5, 'Orange'],
    [110, 5, 'Orange'],
    [90,  4, 'Orange'],
    [120, 5, 'Orange'],
]

def euclidean_distance(point1, point2):
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def knn_predict(dataset, new_point, k=3):
    # Calculate distance from new_point to every point in dataset
    distances = []
    for row in dataset:
        dist = euclidean_distance([row[0], row[1]], new_point)
        distances.append((dist, row[2]))

    # Sort by distance and pick k nearest
    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]

    # Count votes
    votes = {}
    for _, label in k_nearest:
        votes[label] = votes.get(label, 0) + 1

    # Return label with max votes
    return max(votes, key=votes.get)

# Test prediction
test_point = [160, 7]
result = knn_predict(dataset, test_point, k=3)

print("K-Nearest Neighbors (KNN) Classifier")
print("======================================")
print(f"Test Point: weight={test_point[0]}g, size={test_point[1]}cm")
print(f"Predicted Class: {result}")

print("\nAll Predictions:")
for row in dataset:
    pred = knn_predict(dataset, [row[0], row[1]], k=3)
    print(f"  weight={row[0]}g, size={row[1]}cm | Actual: {row[2]} | Predicted: {pred}")
