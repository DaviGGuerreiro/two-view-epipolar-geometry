import cv2
import numpy as np
from two_view_epipolar_geometry.config import EPIPOLAR_IMAGES_FOLDER, SCALE, IMAGES_FOLDER, CALIBRATION_FILE, IMAGE_1, IMAGE_2
from two_view_epipolar_geometry.algorithm import eight_point_algorithm, ransac_fundamental_matrix, sampson_distance, frobenius_diff, seven_point_algorithm, ransac_7_fundamental_matrix
from two_view_epipolar_geometry.visualization import draw_epilines, interactive_epipolar_viewer
import time

def compute_epilines(F, pts, which_image):
    pts_hom = np.hstack([pts, np.ones((pts.shape[0], 1))])
    if which_image == 1:
        return (F @ pts_hom.T).T      # l' = F * x1 (retas na imagem 2)
    else:
        return (F.T @ pts_hom.T).T
    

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
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    good_matches = sorted(good_matches, key=lambda x: x.distance)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

elif descriptor == 'orb':

    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)

    # Ratio test test as Lowe's SIFT paper
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    good_matches = sorted(good_matches, key=lambda x: x.distance)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])


n_total = len(pts1)
all_pts1_hom = np.hstack([pts1, np.ones((n_total, 1))])
all_pts2_hom = np.hstack([pts2, np.ones((n_total, 1))])

t0 = time.perf_counter()
F_7pt_cands = seven_point_algorithm(pts1[:7], pts2[:7])
F_7pt = min(F_7pt_cands, key=lambda F: np.mean(sampson_distance(F, all_pts1_hom, all_pts2_hom)))
t_7pt = (time.perf_counter() - t0) * 1000  # ms

t0 = time.perf_counter()
F_ransac7, mask_ransac7 = ransac_7_fundamental_matrix(
    pts1, pts2, max_iters=8000, threshold=1.0, confidence=0.99
)
t_ransac7 = (time.perf_counter() - t0) * 1000  # ms

t0 = time.perf_counter()
F_8pt = eight_point_algorithm(pts1, pts2)
t_8pt = (time.perf_counter() - t0) * 1000  # ms

t0 = time.perf_counter()
F_ransac8, mask_ransac8 = ransac_fundamental_matrix(
    pts1, pts2, max_iters=8000, threshold=1.0, confidence=0.99
)
t_ransac8 = (time.perf_counter() - t0) * 1000  # ms

t0 = time.perf_counter()
F_cv2, mask_cv2 = cv2.findFundamentalMat(
    pts1, pts2, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99
)
t_cv2 = (time.perf_counter() - t0) * 1000  # ms

mask_cv2_bool = mask_cv2.ravel().astype(bool)

# --- 2. Base comum de avaliação (inliers do OpenCV) ---
ref_pts1 = pts1[mask_cv2_bool]
ref_pts2 = pts2[mask_cv2_bool]
ref_pts1_hom = np.hstack([ref_pts1, np.ones((len(ref_pts1), 1))])
ref_pts2_hom = np.hstack([ref_pts2, np.ones((len(ref_pts2), 1))])

subset_idx = np.linspace(0, len(ref_pts1) - 1, min(50, len(ref_pts1)), dtype=int)
sel_pts1 = ref_pts1[subset_idx]
sel_pts2 = ref_pts2[subset_idx]

# --- 3. Loop de avaliação e geração das imagens ---
mask_top7 = np.zeros(n_total, dtype=bool)
mask_top7[:7] = True

results = [
    ("7pt",      F_7pt,     mask_top7,                    t_7pt),
    ("8pt",      F_8pt,     np.ones(n_total, dtype=bool), t_8pt),
    ("ransac_7", F_ransac7, mask_ransac7,                 t_ransac7),
    ("ransac_8", F_ransac8, mask_ransac8,                 t_ransac8),
    ("cv2",      F_cv2,     mask_cv2_bool,                t_cv2),
]

EPIPOLAR_IMAGES_FOLDER.mkdir(parents=True, exist_ok=True)

print(f"\n=== Comparação ({descriptor.upper()} | {n_total} matches totais) ===")
header = f"{'Algoritmo':<10} | {'Tempo (ms)':>10} | {'Inliers':>13} | {'Sampson (px)':>12} | {'||dF||_F':>10} | {'det(F)':>10} | {'sigma_3':>10}"
print(header)
print("-" * len(header))

for algorithm, F_mat, inlier_mask, elapsed_ms in results:
    sampson_mean = float(np.mean(sampson_distance(F_mat, ref_pts1_hom, ref_pts2_hom)))
    n_inliers = int(np.sum(inlier_mask))
    inlier_pct = 100.0 * n_inliers / n_total
    diff_f = frobenius_diff(F_mat, F_cv2)
    det_f = float(np.linalg.det(F_mat))
    sigma_3 = float(np.linalg.svd(F_mat, compute_uv=False)[2])

    print(
        f"{algorithm:<10} | {elapsed_ms:10.2f} | "
        f"{n_inliers:4d} ({inlier_pct:5.1f}%) | "
        f"{sampson_mean:12.4f} | {diff_f:10.4e} | {det_f:10.2e} | {sigma_3:10.2e}"
    )

    lines1 = compute_epilines(F_mat, sel_pts2, which_image=2)
    img1_epi, _ = draw_epilines(img1.copy(), img2.copy(), lines1, sel_pts1, sel_pts2)

    lines2 = compute_epilines(F_mat, sel_pts1, which_image=1)
    img2_epi, _ = draw_epilines(img2.copy(), img1.copy(), lines2, sel_pts2, sel_pts1)

    resultado = np.hstack((img1_epi, img2_epi))
    out_path = EPIPOLAR_IMAGES_FOLDER / f"{descriptor}_{algorithm}_epipolares.png"
    cv2.imwrite(str(out_path), resultado)

interactive_epipolar_viewer(img1, img2, F_ransac8)