import cv2
import numpy as np


def crop_black_borders(image, threshold=5):
    """Remove black borders from the stitched panorama."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray > threshold).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    rows, cols = mask.shape
    rect = None
    if rows > 0 and cols > 0:
        heights = np.zeros(cols, dtype=np.int32)
        best_area = 0
        for i in range(rows):
            for j in range(cols):
                heights[j] = heights[j] + 1 if mask[i, j] else 0

            stack = []
            for j in range(cols + 1):
                h = heights[j] if j < cols else 0
                while stack and heights[stack[-1]] > h:
                    height = heights[stack.pop()]
                    width = j if not stack else j - stack[-1] - 1
                    area = height * width
                    if area > best_area:
                        best_area = area
                        x_start = 0 if not stack else stack[-1] + 1
                        rect = (x_start, i - height + 1, width, height)
                stack.append(j)

    if rect is not None:
        x, y, w, h = rect
        return image[y:y+h, x:x+w]

    h, w = mask.shape
    min_valid_ratio = 0.99

    top, bottom, left, right = 0, h, 0, w

    for r in range(h):
        if np.mean(mask[r, :]) >= min_valid_ratio:
            top = r
            break

    for r in range(h - 1, -1, -1):
        if np.mean(mask[r, :]) >= min_valid_ratio:
            bottom = r + 1
            break

    for c in range(w):
        if np.mean(mask[top:bottom, c]) >= min_valid_ratio:
            left = c
            break

    for c in range(w - 1, -1, -1):
        if np.mean(mask[top:bottom, c]) >= min_valid_ratio:
            right = c + 1
            break

    return image[top:bottom, left:right]
