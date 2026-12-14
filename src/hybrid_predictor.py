"""Hybrid Sign Predictor: MediaPipe 21-Keypoint LandmarkMLP + Tight-Crop MobileNetV2 + Calibration."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from landmark_utils import FEATURE_DIM, draw_hand_skeleton, extract_hand_features
from train_landmarks import LandmarkMLP
from xai_utils import EVAL_TRANSFORM

CALIBRATION_PATH = Path(__file__).resolve().parent.parent / "models" / "user_calibration.json"


def load_landmark_mlp(model_path: Path, num_classes: int, device: torch.device) -> LandmarkMLP | None:
    if not model_path.exists():
        return None
    mlp = LandmarkMLP(FEATURE_DIM, num_classes).to(device)
    mlp.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    mlp.eval()
    return mlp


def load_calibration_bank() -> dict[str, list[list[float]]]:
    if not CALIBRATION_PATH.exists():
        return {}
    try:
        return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_calibration_bank(bank: dict[str, list[list[float]]]) -> None:
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(bank), encoding="utf-8")


def _calibration_boost(vec: np.ndarray, class_names: list[str], bank: dict[str, list[list[float]]]) -> np.ndarray | None:
    if not bank:
        return None
    vec_norm = np.linalg.norm(vec)
    if vec_norm < 1e-6:
        return None
    v = vec / vec_norm
    scores = np.zeros(len(class_names), dtype=np.float32)
    for idx, cls in enumerate(class_names):
        samples = bank.get(cls)
        if not samples:
            continue
        centroid = np.mean(np.array(samples, dtype=np.float32), axis=0)
        c_norm = np.linalg.norm(centroid)
        if c_norm > 1e-6:
            sim = float(np.dot(v, centroid / c_norm))
            scores[idx] = max(0.0, sim)
    if scores.max() <= 0:
        return None
    exp_s = np.exp((scores - scores.max()) * 8.0)
    return exp_s / exp_s.sum()


def predict_hybrid(
    pil_img: Image.Image,
    cnn_model: torch.nn.Module,
    class_names: list[str],
    device: torch.device,
    landmarker=None,
    landmark_mlp: LandmarkMLP | None = None,
    calibration_bank: dict | None = None,
    require_hands: bool = False,
    draw_skeleton: bool = False,
) -> dict:
    rgb_img = pil_img.convert("RGB")
    num_hands, lm_vec, bbox, hands_list = (0, None, None, [])

    if landmarker is not None:
        num_hands, lm_vec, bbox, hands_list = extract_hand_features(landmarker, rgb_img)

    if require_hands and num_hands == 0:
        return {
            "no_hand": True,
            "num_hands": 0,
            "pred_label": "--",
            "confidence": 0.0,
            "probs": np.zeros(len(class_names), dtype=np.float32),
            "pred_idx": 0,
            "crop_pil": rgb_img,
            "skeleton_rgb": np.array(rgb_img, dtype=np.uint8) if draw_skeleton else None,
        }

    crop_pil = rgb_img.crop(bbox) if bbox is not None else rgb_img
    tensor = EVAL_TRANSFORM(crop_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        probs_cnn = torch.softmax(cnn_model(tensor), dim=1)[0].cpu().numpy()

    probs = probs_cnn
    if num_hands > 0 and landmark_mlp is not None and lm_vec is not None:
        with torch.no_grad():
            t_lm = torch.from_numpy(lm_vec).unsqueeze(0).to(device)
            probs_lm = torch.softmax(landmark_mlp(t_lm), dim=1)[0].cpu().numpy()
        probs = 0.55 * probs_lm + 0.45 * probs_cnn

    if num_hands > 0 and calibration_bank and lm_vec is not None:
        cal_probs = _calibration_boost(lm_vec, class_names, calibration_bank)
        if cal_probs is not None:
            probs = 0.70 * probs + 0.30 * cal_probs

    pred_idx = int(np.argmax(probs))
    skeleton_rgb = None
    if draw_skeleton:
        skeleton_rgb = draw_hand_skeleton(np.array(rgb_img, dtype=np.uint8), hands_list, bbox)

    return {
        "no_hand": False,
        "num_hands": num_hands,
        "pred_label": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probs": probs,
        "pred_idx": pred_idx,
        "crop_pil": crop_pil,
        "lm_vec": lm_vec,
        "skeleton_rgb": skeleton_rgb,
    }
