import cv2
import numpy as np
from two_view_epipolar_geometry.config import EPIPOLAR_IMAGES_FOLDER, SCALE, IMAGES_FOLDER, CALIBRATION_FILE, IMAGE_1, IMAGE_2
from two_view_epipolar_geometry.visualization import draw_epilines

descriptor = 'sift'

img1_raw = cv2.imread(IMAGES_FOLDER / IMAGE_1)
img1_raw = cv2.resize(img1_raw, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
img2_raw = cv2.imread(IMAGES_FOLDER / IMAGE_2)
img2_raw = cv2.resize(img2_raw, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
calib = np.load(CALIBRATION_FILE)
K, dist = calib['K'], calib['dist']

img1 = cv2.undistort(img1_raw, K, dist)
img2 = cv2.undistort(img2_raw, K, dist)

cv2.imshow("teste", img1)
cv2.waitKey(0)
cv2.destroyAllWindows()


if descriptor == 'sift':
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)

    # Ratio test test as Lowe's SIFT paper
    pts1, pts2 = [], []
    for m, n in matches:
        if m.distance < 0.75*n.distance:
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)
    pts1 = np.float32(pts1)
    pts2 = np.float32(pts2)

elif descriptor == 'orb':

    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)

    # Ratio test test as Lowe's SIFT paper
    pts1, pts2 = [], []
    for m, n in matches:
        if m.distance < 0.75*n.distance:
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)
    pts1 = np.float32(pts1)
    pts2 = np.float32(pts2)
    # bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # matches = bf.match(des1, des2)

    # matches = sorted(matches[:50], key = lambda x:x.distance)

    # pts1 = np.float32([kp1[match.queryIdx].pt for match in matches])
    # pts2 = np.float32([kp2[match.trainIdx].pt for match in matches])


F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99)

# Jus
inliers1 = pts1[mask.ravel() == 1]
inliers2 = pts2[mask.ravel() == 1]
subset_idx = np.linspace(0, len(inliers1) - 1, min(50, len(inliers1)), dtype=int)
sel_pts1 = inliers1[subset_idx]
sel_pts2 = inliers2[subset_idx]

lines1 = cv2.computeCorrespondEpilines(sel_pts2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
img1_epi, _ = draw_epilines(img1, img2, lines1, sel_pts1, sel_pts2)
lines2 = cv2.computeCorrespondEpilines(sel_pts1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
img2_epi, _ = draw_epilines(img2, img1, lines2, sel_pts2, sel_pts1)
resultado = np.hstack((img1_epi, img2_epi))

EPIPOLAR_IMAGES_FOLDER.mkdir(parents=True, exist_ok=True)
cv2.imwrite(EPIPOLAR_IMAGES_FOLDER / f'{descriptor}_epipolares.png', resultado)
