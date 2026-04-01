import os
import shutil
from preprocessing import load_images
from pipeline import compare_methods


def main():
    """Run stitching for SIFT and ORB and save final panoramas."""
    IMAGE_DIR = 'BK-H6-imgs'
    OUTPUT_DIR = 'output'
    MAX_WIDTH = 1600
    METHODS = ['SIFT', 'ORB']

    images, gray_images = load_images(IMAGE_DIR, max_width=MAX_WIDTH)

    if os.path.isdir(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    compare_methods(images, gray_images, methods=METHODS, output_dir=OUTPUT_DIR)

    print("Complete!")


if __name__ == '__main__':
    main()

