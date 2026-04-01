import cv2

def create_feature_detector(method='SIFT', nfeatures=5000):
    """Create a feature detector for SIFT or ORB."""
    method = method.upper()
    if method == 'SIFT':
        return cv2.SIFT_create(nfeatures=nfeatures)
    elif method == 'ORB':
        return cv2.ORB_create(nfeatures=nfeatures)
    else:
        raise ValueError(f"This method '{method}' is not supported. "
                         f"Choose 'SIFT' or 'ORB'.")


def detect_and_describe(gray_images, method='SIFT'):
    """Detect keypoints and descriptors for each grayscale image."""
    detector = create_feature_detector(method)
    all_keypoints = []
    all_descriptors = []

    for gray in gray_images:
        kp, des = detector.detectAndCompute(gray, None)
        all_keypoints.append(kp)
        all_descriptors.append(des)

    return all_keypoints, all_descriptors

def match_features(des1, des2, method='SIFT', ratio_thresh=0.75):
    """Match descriptors with KNN and Lowe ratio filtering."""
    if des1 is None or des2 is None:
        return []

    if method.upper() == 'ORB':
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    else:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    return good_matches
