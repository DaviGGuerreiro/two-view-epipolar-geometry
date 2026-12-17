import cv2
import numpy as np
from two_view_epipolar_geometry.config import EPIPOLAR_IMAGES_FOLDER, SCALE, IMAGES_FOLDER, CALIBRATION_FILE
from two_view_epipolar_geometry.algorithm import eight_point_algorithm, ransac_fundamental_matrix, sampson_distance, frobenius_diff
import time

def compute_epilines(F, pts, which_image):
    pts_hom = np.hstack([pts, np.ones((pts.shape[0], 1))])
    if which_image == 1:
        return (F @ pts_hom.T).T      # l' = F * x1 (retas na imagem 2)
    else:
        return (F.T @ pts_hom.T).T
    
def draw_epilines(img1, img2, lines, pts1, pts2):
    h, w = img1.shape[:2]

    if len(img1.shape)>2:
        img1_color = img1.copy()
        img2_color = img2.copy()
    else:
        img1_color = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        img2_color = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)

    np.random.seed(42)
    for r, pt1, pt2 in zip(lines, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        a, b, c = r
        x0, y0 = map(int, [0, -c / b])
        x1, y1 = map(int, [w, -(c + a * w) / b])

        img1_color = cv2.line(img1_color, (x0, y0), (x1, y1), color, 1)
        img1_color = cv2.circle(img1_color, tuple(pt1.astype(int)), 4, color, -1)
        img2_color = cv2.circle(img2_color, tuple(pt2.astype(int)), 4, color, -1)

    return img1_color, img2_color

descriptor = 'sift'

img1_raw = cv2.imread(IMAGES_FOLDER / 'cena_angulo1.jpg')
img1_raw = cv2.resize(img1_raw, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
img2_raw = cv2.imread(IMAGES_FOLDER / 'cena_angulo2.jpg')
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


t0 = time.perf_counter()
F_8pt = eight_point_algorithm(pts1, pts2)
t_8pt = (time.perf_counter() - t0) * 1000  # ms

t0 = time.perf_counter()
F_ransac, mask_ransac = ransac_fundamental_matrix(
    pts1, pts2, max_iters=2000, threshold=1.0, confidence=0.99
)
t_ransac = (time.perf_counter() - t0) * 1000  # ms

t0 = time.perf_counter()
F_cv2, mask_cv2 = cv2.findFundamentalMat(
    pts1, pts2, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99
)
t_cv2 = (time.perf_counter() - t0) * 1000  # ms

mask_cv2_bool = mask_cv2.ravel().astype(bool)

n_total = len(pts1)
ref_pts1 = pts1[mask_cv2_bool]
ref_pts2 = pts2[mask_cv2_bool]
ref_pts1_hom = np.hstack([ref_pts1, np.ones((len(ref_pts1), 1))])
ref_pts2_hom = np.hstack([ref_pts2, np.ones((len(ref_pts2), 1))])

# 50 pontos
subset_idx = np.linspace(0, len(ref_pts1) - 1, min(50, len(ref_pts1)), dtype=int)
sel_pts1 = ref_pts1[subset_idx]
sel_pts2 = ref_pts2[subset_idx]

# --- 3. Loop de avaliação e geração das imagens ---
results = [
    ("8pt",    F_8pt,    np.ones(n_total, dtype=bool), t_8pt),
    ("ransac", F_ransac, mask_ransac,                  t_ransac),
    ("cv2",    F_cv2,    mask_cv2_bool,                t_cv2),
]

EPIPOLAR_IMAGES_FOLDER.mkdir(parents=True, exist_ok=True)

print(f"\n=== Comparação ({descriptor.upper()} | {n_total} matches totais) ===")
header = f"{'Algoritmo':<10} | {'Tempo (ms)':>10} | {'Inliers':>13} | {'Sampson (px)':>12} | {'||dF||_F':>10} | {'det(F)':>10} | {'sigma_3':>10}"
print(header)
print("-" * len(header))

for algorithm, F_mat, inlier_mask, elapsed_ms in results:
    # Métricas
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

    # Desenho das retas epipolares (usando .copy() para não sujar img1/img2 entre iterações)
    lines1 = compute_epilines(F_mat, sel_pts2, which_image=2)
    img1_epi, _ = draw_epilines(img1.copy(), img2.copy(), lines1, sel_pts1, sel_pts2)

    lines2 = compute_epilines(F_mat, sel_pts1, which_image=1)
    img2_epi, _ = draw_epilines(img2.copy(), img1.copy(), lines2, sel_pts2, sel_pts1)

    resultado = np.hstack((img1_epi, img2_epi))
    out_path = EPIPOLAR_IMAGES_FOLDER / f"{descriptor}_{algorithm}_epipolares.png"
    cv2.imwrite(str(out_path), resultado)
