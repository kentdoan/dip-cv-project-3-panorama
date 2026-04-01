import cv2
import numpy as np


def estimate_homography(kp1, kp2, matches, reproj_thresh=5.0):
    """Estimate a homography matrix with RANSAC from matched keypoints."""
    if len(matches) < 4:
        return None, None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, reproj_thresh)

    return H, mask
