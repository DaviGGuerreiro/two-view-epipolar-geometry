from pathlib import Path

def _find_project_root():
    folders = Path(__file__).resolve().parents
    for folder in folders:
        if (folder / "pyproject.toml").exists():
            return folder
    raise FileNotFoundError("PyProject.toml não foi encontrado")

PROJECT_ROOT = _find_project_root()
CALIBRATION_FOLDER = PROJECT_ROOT / "fotos_calib"
IMAGES_FOLDER = PROJECT_ROOT / "images"