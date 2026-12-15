"""Shared paths, model constants, and preprocessing configuration."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "unified_dataset"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEB_DIR = PROJECT_ROOT / "web"

MODEL_PATH = MODEL_DIR / "mobilenetv2_isl.pth"
LANDMARK_MLP_PATH = MODEL_DIR / "landmark_mlp.pth"
LANDMARK_BILSTM_PATH = MODEL_DIR / "landmark_bilstm.pth"
AE_PATH = MODEL_DIR / "gesture_autoencoder.pth"
AE_CFG_PATH = MODEL_DIR / "ae_config.json"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
TASK_PATH = MODEL_DIR / "hand_landmarker.task"
CALIBRATION_PATH = MODEL_DIR / "user_calibration.json"

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
LANDMARK_FEATURE_DIM = 136


def load_class_names(path: Path = CLASS_NAMES_PATH) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))
