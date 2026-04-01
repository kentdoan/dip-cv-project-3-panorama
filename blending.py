import cv2
import numpy as np


def weighted_blend(warped_images, weight_maps, canvas_h, canvas_w):
    """Blend warped images using per-pixel weight maps."""
    numerator = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
    denominator = np.zeros((canvas_h, canvas_w), dtype=np.float64)

    for warped, w_map in zip(warped_images, weight_maps):
        numerator += warped.astype(np.float64) * w_map[:, :, np.newaxis]
        denominator += w_map

    denominator[denominator == 0] = 1
    blended = numerator / denominator[:, :, np.newaxis]
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_weight_map(warped_image):
    """Compute a distance-transform weight map for one warped image."""
    mask = (cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8)
    weight = cv2.distanceTransform(mask, cv2.DIST_L2, 5).astype(np.float64)
    return weight


def sharpen_image(image, amount=0.7):
    """Apply unsharp masking to recover local detail after warping."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return sharpened
