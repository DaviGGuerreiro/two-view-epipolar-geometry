import cv2
import numpy as np
from pathlib import Path
from two_view_epipolar_geometry.config import CALIBRATION_FOLDER, CALIBRATION_FILE, SCALE, CHECKERBOARD

SQUARE_SIZE = 25.0  
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []
imgpoints = []

images = list(CALIBRATION_FOLDER.rglob('*.jpg'))
images = [image_path.resolve() for image_path in images]
img_shape = None
print(f"Encontradas {len(images)} imagens. Processando...")

for fname in images:
    img = cv2.imread(fname)
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_shape = gray.shape[::-1]
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        objpoints.append(objp)
        corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners_subpix)
        cv2.drawChessboardCorners(img, CHECKERBOARD, corners_subpix, ret)

        cv2.imshow("teste", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"[Aviso] Tabuleiro não encontrado em: {fname}")

cv2.destroyAllWindows()

if len(objpoints) > 0:
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    print("\n--- Resultado da Calibração ---")
    print(f"Erro RMS de reprojeção: {ret:.4f} pixels")
    print("Matriz Intrínseca (K):\n", K)
    print("Coeficientes de Distorção (k1, k2, p1, p2, k3):\n", dist)

    np.savez(CALIBRATION_FILE, K=K, dist=dist)
    print("\nParâmetros salvos em 'calib.npz'.")
else:
    print("Nenhuma imagem válida foi detectada. Verifique o tamanho CHECKERBOARD.")
