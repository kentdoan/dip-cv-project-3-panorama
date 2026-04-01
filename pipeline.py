import cv2
import numpy as np
import os

from preprocessing import cylindrical_warp_images
from features import detect_and_describe, match_features
from homography import estimate_homography
from blending import weighted_blend, compute_weight_map, sharpen_image
from crop import crop_black_borders


def stitch_multiple_images(images, gray_images, method='SIFT',
                           ratio_thresh=0.75, output_dir='output'):
    """Stitch multiple images into a panorama for one feature method."""
    n = len(images)
    os.makedirs(output_dir, exist_ok=True)

    cyl_images, cyl_grays, _ = cylindrical_warp_images(images, gray_images)

    all_kp, all_des = detect_and_describe(cyl_grays, method)

    ref_idx = n // 2

    pairwise_H = {}
    for i in range(n - 1):
        matches = match_features(all_des[i], all_des[i + 1], method, ratio_thresh)
        H, _ = estimate_homography(all_kp[i], all_kp[i + 1], matches)
        pairwise_H[(i, i + 1)] = H

    H_to_ref = [None] * n
    H_to_ref[ref_idx] = np.eye(3, dtype=np.float64)

    for i in range(ref_idx - 1, -1, -1):
        H_pair = pairwise_H.get((i, i + 1))
        H_to_ref[i] = H_to_ref[i + 1] @ H_pair if H_pair is not None else H_to_ref[i + 1]

    for i in range(ref_idx + 1, n):
        H_pair = pairwise_H.get((i - 1, i))
        H_to_ref[i] = H_to_ref[i - 1] @ np.linalg.inv(H_pair) if H_pair is not None else H_to_ref[i - 1]

    all_corners = []
    for i in range(n):
        h, w = cyl_images[i].shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(corners, H_to_ref[i]))

    all_corners = np.concatenate(all_corners, axis=0)
    x_min, y_min = np.int32(all_corners.min(axis=0).ravel())
    x_max, y_max = np.int32(all_corners.max(axis=0).ravel())

    translation = np.array([
        [1, 0, -x_min],
        [0, 1, -y_min],
        [0, 0, 1]
    ], dtype=np.float64)

    canvas_w = x_max - x_min
    canvas_h = y_max - y_min

    warped_images = []
    weight_maps = []
    for i in range(n):
        H_full = translation @ H_to_ref[i]
        warped = cv2.warpPerspective(
            cyl_images[i], H_full, (canvas_w, canvas_h), flags=cv2.INTER_LANCZOS4
        )
        warped_images.append(warped)
        weight_maps.append(compute_weight_map(warped))

    panorama = weighted_blend(warped_images, weight_maps, canvas_h, canvas_w)

    panorama = sharpen_image(panorama)
    panorama = crop_black_borders(panorama)

    cv2.imwrite(os.path.join(output_dir, f"panorama_{method}.png"), panorama)
    return panorama


def compare_methods(images, gray_images, methods=('SIFT', 'ORB'),
                    output_dir='output'):
    """Run stitching for all methods and save each final panorama."""
    for method in methods:
        stitch_multiple_images(images, gray_images, method=method, output_dir=output_dir)
