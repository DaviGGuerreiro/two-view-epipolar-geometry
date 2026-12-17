from pathlib import Path

def _find_project_root():
    folders = Path(__file__).resolve().parents
    for folder in folders:
        if (folder / "pyproject.toml").exists():
            return folder
    raise FileNotFoundError("PyProject.toml não foi encontrado")

PROJECT_ROOT = _find_project_root()
CALIBRATION_FOLDER = PROJECT_ROOT / "calib_a55"
CALIBRATION_FILE = CALIBRATION_FOLDER / 'calib.npz'
CHECKERBOARD = (9, 6)

SCALE = 0.2

IMAGES_FOLDER = PROJECT_ROOT / "images"
EPIPOLAR_IMAGES_FOLDER = PROJECT_ROOT / "epipolar_images"
IMAGE_1 = "tab_livro_2.jpg"
IMAGE_2 = "tab_livro_3.jpg"