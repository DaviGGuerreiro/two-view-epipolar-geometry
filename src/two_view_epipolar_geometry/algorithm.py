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

def frobenius_diff(F_est, F_ref):
    """Normaliza ambas pela norma de Frobenius e alinha o sinal antes da diferença."""
    F1 = F_est / np.linalg.norm(F_est, 'fro')
    F2 = F_ref / np.linalg.norm(F_ref, 'fro')
    if np.sum(F1 * F2) < 0:  # alinha sinal (F e -F são equivalentes)
        F1 = -F1
    return np.linalg.norm(F1 - F2, 'fro')

def seven_point_algorithm(pts1, pts2):
    """
    Estima a Matriz Fundamental F usando o Algoritmo dos 7 Pontos Normalizado.
    pts1, pts2: arrays (7, 2) em pixels.
    Retorna: lista com 1 ou 3 matrizes F (3, 3) candidatas já desnormalizadas.
    """
    assert pts1.shape[0] == 7 and pts2.shape[0] == 7, "O algoritmo exige exatamente 7 pontos."

    pts1_norm, T1 = normalize_points(pts1)
    pts2_norm, T2 = normalize_points(pts2)

    u1, v1 = pts1_norm[:, 0], pts1_norm[:, 1]
    u2, v2 = pts2_norm[:, 0], pts2_norm[:, 1]

    #Montagem da matriz A (7 x 9)
    A = np.column_stack([
        u2 * u1, u2 * v1, u2,
        v2 * u1, v2 * v1, v2,
        u1,      v1,      np.ones_like(u1)
    ])

    # Base do espaço nulo (duas últimas linhas de Vt)
    _, _, Vt = np.linalg.svd(A)
    F1 = Vt[-1].reshape(3, 3)
    F2 = Vt[-2].reshape(3, 3)

    # Coeficientes do polinômio cúbico p(a) = det(a*F1 + (1-a)*F2)
    def det_comb(a):
        return np.linalg.det(a * F1 + (1.0 - a) * F2)

    p0 = det_comb(0.0)
    p1 = det_comb(1.0)
    pm1 = det_comb(-1.0)
    p2 = det_comb(2.0)

    c0 = p0
    c2 = 0.5 * (p1 + pm1) - c0
    c3 = (p2 - c0 - 4.0 * c2 - (p1 - pm1)) / 6.0
    c1 = 0.5 * (p1 - pm1) - c3

    # 5. Apenas raízes reais do polinômio cúbico
    roots = np.roots([c3, c2, c1, c0])
    real_roots = roots[np.abs(roots.imag) < 1e-7].real

    # Monta, desnormaliza e normaliza a escala de cada solução real
    F_candidates = []
    for a in real_roots:
        F_norm = a * F1 + (1.0 - a) * F2
        F = T2.T @ F_norm @ T1
        norm = np.linalg.norm(F)
        if norm > 1e-12:
            F_candidates.append(F / norm)

    return F_candidates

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


def ransac_fundamental_matrix(
    pts1, pts2, max_iters=2000, threshold=1.0, confidence=0.99, seed=42
):
    """
    Estima F de forma robusta usando RANSAC adaptativo + Algoritmo dos 8 Pontos.
    """
    rng = np.random.default_rng(seed)
    n_pts = pts1.shape[0]

    pts1_hom = np.hstack([pts1, np.ones((n_pts, 1))])
    pts2_hom = np.hstack([pts2, np.ones((n_pts, 1))])

    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = 0
    best_std = np.inf

    num_iters = max_iters
    i = 0

    while i < num_iters:
        # 8 pontos aleatórios
        idx = rng.choice(n_pts, size=8, replace=False)

        # Estima F com esses 8 pontos
        F_cand = eight_point_algorithm(pts1[idx], pts2[idx])

        # Verifica threshold do erro de Sampson
        errors = sampson_distance(F_cand, pts1_hom, pts2_hom)
        inliers = errors < threshold
        count = int(np.sum(inliers))

        if count > 0:
            inlier_std = float(np.std(errors[inliers]))

            # 4. Atualiza melhor modelo (mais inliers OU empate com menor desvio padrão)
            if (count > best_count) or (count == best_count and inlier_std < best_std):
                best_count = count
                best_std = inlier_std
                best_inliers = inliers

                # 5. Atualiza N adaptativamente (Hartley & Zisserman, Alg. 4.5)
                inlier_ratio = count / n_pts
                prob_all_inliers = inlier_ratio ** 8  # s = 8 pontos

                if prob_all_inliers >= 1.0 - 1e-12:
                    num_iters = 0  # 100% inliers, pode encerrar
                elif prob_all_inliers > 0.0:
                    n_adapt = np.log(1.0 - confidence) / np.log(1.0 - prob_all_inliers)
                    num_iters = min(max_iters, int(np.ceil(n_adapt)))

        i += 1

    # 6. Refinamento final: recalcula F usando TODOS os inliers encontrados
    if best_count >= 8:
        F_best = eight_point_algorithm(pts1[best_inliers], pts2[best_inliers])
    else:
        F_best = eight_point_algorithm(pts1, pts2)

    return F_best, best_inliers

def ransac_7_fundamental_matrix(
    pts1, pts2, max_iters=2000, threshold=1.0, confidence=0.99, seed=42
):
    """
    Estima F de forma robusta usando RANSAC adaptativo + Algoritmo dos 8 Pontos.
    """
    rng = np.random.default_rng(seed)
    n_pts = pts1.shape[0]

    pts1_hom = np.hstack([pts1, np.ones((n_pts, 1))])
    pts2_hom = np.hstack([pts2, np.ones((n_pts, 1))])

    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = 0
    best_std = np.inf

    num_iters = max_iters
    i = 0

    while i < num_iters:
        # 7 pontos aleatórios
        idx = rng.choice(n_pts, size=7, replace=False)

        # Estima F com esses 7 pontos
        F_candidates = seven_point_algorithm(pts1[idx], pts2[idx])

        # Verifica threshold do erro de Sampson
        for F_cand in F_candidates:
            errors = sampson_distance(F_cand, pts1_hom, pts2_hom)
            inliers = errors < threshold
            count = int(np.sum(inliers))

            if count > 0:
                inlier_std = float(np.std(errors[inliers]))

                # 4. Atualiza melhor modelo (mais inliers OU empate com menor desvio padrão)
                if (count > best_count) or (count == best_count and inlier_std < best_std):
                    best_count = count
                    best_std = inlier_std
                    best_inliers = inliers

                    # 5. Atualiza N adaptativamente (Hartley & Zisserman, Alg. 4.5)
                    inlier_ratio = count / n_pts
                    prob_all_inliers = inlier_ratio ** 8  # s = 8 pontos

                    if prob_all_inliers >= 1.0 - 1e-12:
                        num_iters = 0  # 100% inliers, pode encerrar
                    elif prob_all_inliers > 0.0:
                        n_adapt = np.log(1.0 - confidence) / np.log(1.0 - prob_all_inliers)
                        num_iters = min(max_iters, int(np.ceil(n_adapt)))

        i += 1

    # 6. Refinamento final: recalcula F usando TODOS os inliers encontrados
    if best_count >= 8:
        F_best = eight_point_algorithm(pts1[best_inliers], pts2[best_inliers])
    else:
        F_best = eight_point_algorithm(pts1, pts2)

    return F_best, best_inliers