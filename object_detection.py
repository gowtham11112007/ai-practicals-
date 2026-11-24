import numpy as np

# Object Detection simulation using a pre-trained model concept
# Demonstrates sliding window + template matching on a simple pixel grid

# Simulate a small "scene" image (10x10) as a 2D array
# 1 = object pixel, 0 = background
scene = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
], dtype=float)

# Templates for known objects
templates = {
    'Square3x3': np.ones((3, 3)),   # 3x3 block of 1s
    'Square2x2': np.ones((2, 2)),   # 2x2 block of 1s
}

def template_match(scene, template):
    sh, sw = scene.shape
    th, tw = template.shape
    detections = []
    best_score = 0

    for r in range(sh - th + 1):
        for c in range(sw - tw + 1):
            window = scene[r:r+th, c:c+tw]
            # Score = number of matching pixels / template size
            score = np.sum(window == template) / (th * tw)
            if score > best_score:
                best_score = score
            if score >= 0.9:  # 90% match threshold
                detections.append((r, c, score))
    return detections, best_score

print("Object Detection using Template Matching")
print("==========================================")
print("Scene (1=object pixel, 0=background):")
for row in scene.astype(int):
    print(" ", " ".join(str(v) for v in row))

print()
for name, template in templates.items():
    detections, best = template_match(scene, template)
    print(f"Template: {name} ({template.shape[0]}x{template.shape[1]})")
    print(f"  Best match score: {best:.2f}")
    if detections:
        print(f"  Detected at positions (row, col):")
        for r, c, score in detections:
            print(f"    Row={r}, Col={c}, Score={score:.2f}")
    else:
        print("  No strong match found")
    print()
