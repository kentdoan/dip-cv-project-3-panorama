import cv2
import numpy as np
import os
import glob

def load_images(image_dir, max_width=1600):
    """Load images from a folder and return color and grayscale lists."""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
    image_paths.sort()

    if len(image_paths) < 2:
        raise ValueError(f"Error: At least 2 images required in '{image_dir}' to create panorama.")

    images = []
    gray_images = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / w
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        images.append(img)
        gray_images.append(gray)

    return images, gray_images

def estimate_focal_length(image_width, fov_deg=55):
    """Estimate focal length from image width and camera field of view."""
    return image_width / (2 * np.tan(np.radians(fov_deg / 2)))


def cylindrical_warp(img, f):
    """Project an image onto a cylindrical surface."""
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2

    y_coords, x_coords = np.mgrid[0:h, 0:w]

    theta = (x_coords - cx) / f
    h_cyl = (y_coords - cy) / f

    x_src = f * np.tan(theta) + cx
    y_src = h_cyl * f / np.cos(theta) + cy

    map_x = x_src.astype(np.float32)
    map_y = y_src.astype(np.float32)

    warped = cv2.remap(img, map_x, map_y, cv2.INTER_LANCZOS4,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    mask = ((x_src >= 0) & (x_src < w) &
            (y_src >= 0) & (y_src < h)).astype(np.uint8) * 255

    return warped, mask


def cylindrical_warp_images(images, gray_images, focal_length=None):
    """Apply cylindrical projection to all input images."""
    if focal_length is None:
        w = images[0].shape[1]
        focal_length = estimate_focal_length(w)

    cyl_images = []
    cyl_grays = []
    for img, gray in zip(images, gray_images):
        cyl_img, mask = cylindrical_warp(img, focal_length)
        cyl_gray, _ = cylindrical_warp(gray, focal_length)

        cols = np.any(mask > 0, axis=0)
        rows = np.any(mask > 0, axis=1)
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        cyl_img = cyl_img[y_min:y_max+1, x_min:x_max+1]
        cyl_gray = cyl_gray[y_min:y_max+1, x_min:x_max+1]

        cyl_images.append(cyl_img)
        cyl_grays.append(cyl_gray)

    return cyl_images, cyl_grays, focal_length
