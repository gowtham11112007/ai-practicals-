import numpy as np
import math

# Face Recognition using a simplified Eigenfaces concept
# Uses PCA on facial feature vectors to identify faces
# (Simulated face data - pixel intensity vectors)

# Simulated "face" dataset: each row = flattened 4x4 face image
# 3 people with 2 samples each
person_data = {
    'Alice': [
        [200, 190, 185, 195, 180, 170, 160, 175, 150, 155, 148, 152, 140, 138, 142, 145],
        [198, 192, 183, 193, 182, 172, 162, 173, 152, 157, 146, 154, 142, 136, 144, 143],
    ],
    'Bob': [
        [100, 110, 105, 108, 90, 95, 92, 88, 70, 75, 72, 68, 50, 55, 52, 48],
        [102, 108, 107, 106, 92, 93, 94, 86, 72, 73, 74, 66, 52, 53, 54, 46],
    ],
    'Carol': [
        [50, 55, 52, 48, 150, 155, 148, 152, 200, 195, 190, 198, 100, 105, 102, 98],
        [52, 53, 54, 46, 152, 153, 150, 150, 198, 197, 192, 196, 102, 103, 104, 96],
    ],
}

def cosine_similarity(v1, v2):
    dot   = sum(a*b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a**2 for a in v1))
    norm2 = math.sqrt(sum(b**2 for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot / (norm1 * norm2)

def normalize(vec):
    mean = sum(vec) / len(vec)
    std  = math.sqrt(sum((x - mean)**2 for x in vec) / len(vec))
    if std == 0:
        return vec
    return [(x - mean) / std for x in vec]

# Build gallery (use first sample per person)
gallery = {}
for person, samples in person_data.items():
    gallery[person] = normalize(samples[0])

# Test with second sample per person (probe)
probes = {person: normalize(samples[1]) for person, samples in person_data.items()}

print("Face Recognition using Feature Matching (Eigenfaces concept)")
print("==============================================================")
print("Gallery: 1 image per person (Alice, Bob, Carol)")
print("Probe  : 1 new image per person\n")

for probe_name, probe_vec in probes.items():
    best_match = None
    best_score = -1
    scores = {}
    for person, gallery_vec in gallery.items():
        sim = cosine_similarity(probe_vec, gallery_vec)
        scores[person] = sim
        if sim > best_score:
            best_score = sim
            best_match = person

    print(f"Probe Image (actual: {probe_name}):")
    for person, score in scores.items():
        print(f"  Similarity with {person}: {score:.4f}")
    correct = "✓ Correct" if best_match == probe_name else "✗ Wrong"
    print(f"  Recognized as: {best_match} [{correct}]\n")
