import cv2
import numpy as np


def _ensure_bgr(img):
    """Garante que a imagem esteja em 3 canais (BGR) para desenhar colorido."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()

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

def _draw_epiline(img, line, color, thickness=1):
    """
    Desenha a reta a*x + b*y + c = 0 dentro dos limites da imagem,
    tratando tanto retas horizontais quanto verticais.
    """
    h, w = img.shape[:2]
    a, b, c = line

    if abs(b) > abs(a):
        # Reta mais horizontal: cruza x = 0 e x = w
        pt1 = (0, int(round(-c / b)))
        pt2 = (w, int(round(-(c + a * w) / b)))
    else:
        # Reta mais vertical: cruza y = 0 e y = h
        pt1 = (int(round(-c / a)), 0)
        pt2 = (int(round(-(c + b * h) / a)), h)

    # Recorta a reta exatamente para a área visível da imagem
    inside, p1_clip, p2_clip = cv2.clipLine((0, 0, w, h), pt1, pt2)
    if inside:
        cv2.line(img, p1_clip, p2_clip, color, thickness, cv2.LINE_AA)


def interactive_epipolar_viewer(img1, img2, F, window_name="Geometria Epipolar Interativa"):
    """
    Abre as duas imagens lado a lado.
    - Clique esquerdo na imagem da esquerda -> desenha a reta epipolar na direita.
    - Clique esquerdo na imagem da direita  -> desenha a reta epipolar na esquerda.
    - Tecla 'c': limpa os desenhos.
    - Tecla 'q' ou ESC: fecha a janela.
    """
    base1 = _ensure_bgr(img1)
    base2 = _ensure_bgr(img2)
    w1 = base1.shape[1]

    # Estado mutável compartilhado com o callback do mouse
    state = {
        "img1": base1.copy(),
        "img2": base2.copy(),
        "rng": np.random.default_rng(),
    }

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Cor vibrante aleatória para parear o ponto clicado com sua reta
        color = tuple(int(c) for c in state["rng"].integers(60, 255, size=3))

        if x < w1:
            # Clique na imagem da esquerda (img1) -> reta na direita (l' = F * x1)
            pt_hom = np.array([x, y, 1.0], dtype=np.float64)
            line2 = F @ pt_hom
            cv2.circle(state["img1"], (x, y), 3, color, -1, cv2.LINE_AA)
            _draw_epiline(state["img2"], line2, color)
        else:
            # Clique na imagem da direita (img2) -> reta na esquerda (l = F^T * x2)
            x_local = x - w1
            pt_hom = np.array([x_local, y, 1.0], dtype=np.float64)
            line1 = F.T @ pt_hom
            cv2.circle(state["img2"], (x_local, y), 3, color, -1, cv2.LINE_AA)
            _draw_epiline(state["img1"], line1, color)

        cv2.imshow(window_name, np.hstack((state["img1"], state["img2"])))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    cv2.imshow(window_name, np.hstack((state["img1"], state["img2"])))

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):  # ESC ou 'q' para sair
            break
        elif key == ord("c"):      # 'c' para limpar a tela
            state["img1"] = base1.copy()
            state["img2"] = base2.copy()
            cv2.imshow(window_name, np.hstack((state["img1"], state["img2"])))

    cv2.destroyWindow(window_name)