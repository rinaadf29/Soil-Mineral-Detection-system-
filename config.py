"""All paths and limits live here, so there is one place to change them."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _path(env_name, default):
    """A folder can be moved with an environment variable (the tests use this)."""
    return Path(os.environ.get(env_name, default))


DATASET_DIR = _path("SOIL_DATASET_DIR", BASE_DIR / "dataset")
MODEL_DIR = _path("SOIL_MODEL_DIR", BASE_DIR / "models")
UPLOAD_DIR = _path("SOIL_UPLOAD_DIR", BASE_DIR / "static" / "uploads")
DB_PATH = _path("SOIL_DB_PATH", BASE_DIR / "database" / "soil.db")

SOIL_MODEL_PATH = MODEL_DIR / "soil_classifier" / "model.joblib"
NUTRIENT_MODEL_PATH = MODEL_DIR / "nutrient_predictor" / "model.joblib"
MINERAL_MODEL_PATH = MODEL_DIR / "mineral_classifier" / "model.joblib"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
RANDOM_STATE = 42

SOIL_CLASSES = ["sandy", "clay", "loamy", "silty"]
MINERALS = ["quartz", "kaolinite", "illite", "calcite", "feldspar", "montmorillonite"]

DISCLAIMER = ("AI predictions are preliminary estimates and must be validated "
              "with laboratory soil testing.")
