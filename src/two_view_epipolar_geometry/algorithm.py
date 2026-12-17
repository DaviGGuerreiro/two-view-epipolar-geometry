import numpy as np

def normalize_points(pts):
    """
    pts: array (N, 2) com coordenadas (u, v)
    Retorna:
      pts_norm: array (N, 3) em coordenadas homogêneas normalizadas
      T: matriz de transformação (3, 3)
    """
    centroid = np.mean(pts, axis=0)
    
    # translação para a origem e distância média
    shifted = pts - centroid
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))

    # Fator para normalização
    s = np.sqrt(2.0) / mean_dist + 1e-12

    T = np.array([
        [s, 0.0, -s * centroid[0]],
        [0.0, s, -s * centroid[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # 5. Converter para homogêneas (N, 3) e aplicar T
    pts_hom = np.hstack([pts, np.ones((pts.shape[0], 1))])
    pts_norm = (T @ pts_hom.T).T

    return pts_norm, T

import numpy as np

def eight_point_algorithm(pts1, pts2):
    """
    Estima a Matriz Fundamental F usando o Algoritmo dos 8 Pontos Normalizado.
    pts1, pts2: arrays (N, 2) em pixels (N >= 8).
    """
    # 1. Normalização de Hartley
    pts1_norm, T1 = normalize_points(pts1)
    pts2_norm, T2 = normalize_points(pts2)

    u1, v1 = pts1_norm[:, 0], pts1_norm[:, 1]
    u2, v2 = pts2_norm[:, 0], pts2_norm[:, 1]

    # 2. Montagem da matriz A (N x 9) para x2^T * F * x1 = 0
    A = np.column_stack([
        u2 * u1, u2 * v1, u2,
        v2 * u1, v2 * v1, v2,
        u1,      v1,      np.ones_like(u1)
    ])

    # 3. Resolver Af = 0 via SVD (última linha de Vt)
    _, _, Vt = np.linalg.svd(A)
    F_norm = Vt[-1].reshape(3, 3)

    # 4. Impor restrição de posto 2 (zerar o menor valor singular)
    U, S, Vt_f = np.linalg.svd(F_norm)
    S[2] = 0.0
    F_norm = U @ np.diag(S) @ Vt_f

    # 5. Desnormalizar para o espaço de pixels
    F = T2.T @ F_norm @ T1

    # Normalização de escala (opcional, evita números muito pequenos/grandes)
    return F / np.linalg.norm(F)


def sampson_distance(F, pts1_hom, pts2_hom):
    """
    Calcula o erro de Sampson (em pixels) para todos os pares de pontos.
    pts1_hom, pts2_hom: arrays (N, 3) em coordenadas homogêneas.
    """
    Fx1 = (F @ pts1_hom.T).T       # (N, 3) -> retas epipolares na img 2
    Ftx2 = (F.T @ pts2_hom.T).T    # (N, 3) -> retas epipolares na img 1

    # x2^T * F * x1 para cada par
    numerador = np.sum(pts2_hom * Fx1, axis=1) ** 2
    denominador = Fx1[:, 0]**2 + Fx1[:, 1]**2 + Ftx2[:, 0]**2 + Ftx2[:, 1]**2 + 1e-12

    return np.sqrt(numerador / denominador)


def ransac_fundamental_matrix(pts1, pts2, num_iters=2000, threshold=1.0, seed=42):
    """
    Estima F de forma robusta usando RANSAC + Algoritmo dos 8 Pontos.
    """
    rng = np.random.default_rng(seed)
    n_pts = pts1.shape[0]

    # Pré-calcula coordenadas homogêneas uma única vez fora do loop
    pts1_hom = np.hstack([pts1, np.ones((n_pts, 1))])
    pts2_hom = np.hstack([pts2, np.ones((n_pts, 1))])

    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = 0

    for _ in range(num_iters):
        # 1. Sorteia 8 pares aleatórios sem repetição
        idx = rng.choice(n_pts, size=8, replace=False)

        # 2. Estima F candidata com os 8 pontos
        F_cand = eight_point_algorithm(pts1[idx], pts2[idx])

        # 3. Avalia erro de Sampson em todos os pontos
        errors = sampson_distance(F_cand, pts1_hom, pts2_hom)
        inliers = errors < threshold
        count = np.sum(inliers)

        # 4. Atualiza melhor modelo
        if count > best_count:
            best_count = count
            best_inliers = inliers

    # 5. Refinamento final: recalcula F usando TODOS os inliers encontrados
    if best_count >= 8:
        F_best = eight_point_algorithm(pts1[best_inliers], pts2[best_inliers])
    else:
        F_best = eight_point_algorithm(pts1, pts2)

    return F_best, best_inliers