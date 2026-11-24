import numpy as np

# Image Segmentation using simple thresholding and region-based approach
# Simulates segmenting a grayscale image into regions

# Create a synthetic 8x8 grayscale image (pixel values 0-255)
image = np.array([
    [ 10,  15,  12, 200, 210, 205, 198, 202],
    [ 20,  18,  22, 195, 220, 215, 190, 208],
    [ 14,  25,  10, 205, 200, 210, 215, 198],
    [100, 110, 105,  90,  95, 102,  88,  92],
    [210, 205, 200,  18,  12,  20,  15,  10],
    [195, 215, 210,  22,  25,  18,  12,  20],
    [202, 198, 215,  14,  10,  25,  20,  22],
    [208, 190, 200,  10,  20,  15,  18,  12],
], dtype=np.uint8)

print("Image Segmentation using Thresholding")
print("=======================================")
print(f"Image Size: {image.shape[0]}x{image.shape[1]} pixels")

print("\nOriginal Image (pixel values):")
for row in image:
    print(" ", " ".join(f"{v:3d}" for v in row))

# Method 1: Simple Threshold Segmentation
threshold = 100
segmented = np.where(image > threshold, 255, 0)  # bright=255, dark=0

print("\nSegmented Image (0=dark region, 255=bright region):")
for row in segmented:
    print(" ", " ".join(f"{v:3d}" for v in row))

# Count pixels in each region
dark_pixels   = np.sum(segmented == 0)
bright_pixels = np.sum(segmented == 255)
print(f"\nDark Region  (background): {dark_pixels} pixels")
print(f"Bright Region (foreground): {bright_pixels} pixels")

# Method 2: Multi-level segmentation (3 levels)
def multi_threshold(image, thresholds):
    result = np.zeros_like(image)
    result[image <= thresholds[0]] = 0
    result[(image > thresholds[0]) & (image <= thresholds[1])] = 128
    result[image > thresholds[1]] = 255
    return result

multi_seg = multi_threshold(image, [50, 150])
print("\nMulti-level Segmented Image (0=dark, 128=mid, 255=bright):")
for row in multi_seg:
    print(" ", " ".join(f"{v:3d}" for v in row))

dark  = np.sum(multi_seg == 0)
mid   = np.sum(multi_seg == 128)
bright= np.sum(multi_seg == 255)
print(f"\nDark={dark} px | Mid={mid} px | Bright={bright} px")
