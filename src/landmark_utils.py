"""MediaPipe 21-keypoint hand landmark extraction, feature engineering, and skeleton rendering."""

from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
FINGERTIP_IDS = [4, 8, 12, 16, 20]
FEATURE_DIM = 136  # 2 hands * (21*3 coords + 5 fingertip-to-wrist distances)


def create_hand_landmarker(num_hands: int = 2, min_confidence: float = 0.35) -> vision.HandLandmarker:
    if not TASK_PATH.exists():
        raise FileNotFoundError(f"MediaPipe task model not found: {TASK_PATH}")
    base_options = mp_tasks.BaseOptions(model_asset_path=str(TASK_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=num_hands,
        min_hand_detection_confidence=min_confidence,
        min_hand_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
        running_mode=vision.RunningMode.IMAGE,
    )
    return vision.HandLandmarker.create_from_options(options)


def _encode_single_hand(hand_lms) -> np.ndarray:
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)  # (21, 3)
    wrist = coords[0:1, :]
    rel = coords - wrist
    scale = float(np.linalg.norm(rel[:, :2], axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    norm_coords = rel / scale
    tip_dists = np.linalg.norm(norm_coords[FINGERTIP_IDS, :2], axis=1)  # (5,)
    return np.concatenate([norm_coords.flatten(), tip_dists]).astype(np.float32)  # (68,)


def extract_hand_features(landmarker: vision.HandLandmarker, pil_or_rgb: Image.Image | np.ndarray):
    """
    Detect up to 2 hands and return:
        (num_hands, features_136d, bbox_xyxy_or_None, hand_landmarks_list)
    """
    if isinstance(pil_or_rgb, Image.Image):
        rgb_np = np.array(pil_or_rgb.convert("RGB"), dtype=np.uint8)
    else:
        rgb_np = np.ascontiguousarray(pil_or_rgb, dtype=np.uint8)

    h, w, _ = rgb_np.shape
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_np)
    result = landmarker.detect(mp_img)
    hands = result.hand_landmarks or []

    if not hands:
        return 0, np.zeros(FEATURE_DIM, dtype=np.float32), None, []

    # Sort hands left-to-right by wrist X for canonical 2-hand ordering
    hands_sorted = sorted(hands, key=lambda lms: lms[0].x)
    feat_parts = [_encode_single_hand(lms) for lms in hands_sorted[:2]]
    while len(feat_parts) < 2:
        feat_parts.append(np.zeros(68, dtype=np.float32))
    features = np.concatenate(feat_parts).astype(np.float32)

    all_x = [lm.x * w for lms in hands_sorted for lm in lms]
    all_y = [lm.y * h for lms in hands_sorted for lm in lms]
    pad = int(0.18 * max(max(all_x) - min(all_x), max(all_y) - min(all_y), 40))
    x1 = max(0, int(min(all_x)) - pad)
    y1 = max(0, int(min(all_y)) - pad)
    x2 = min(w, int(max(all_x)) + pad)
    y2 = min(h, int(max(all_y)) + pad)

    return len(hands_sorted), features, (x1, y1, x2, y2), hands_sorted


def draw_hand_skeleton(
    rgb_np: np.ndarray,
    hands_list: list,
    bbox: tuple[int, int, int, int] | None = None,
    box_color: tuple[int, int, int] = (34, 197, 94),
) -> np.ndarray:
    """Draw 21-keypoint hand skeleton (white bones + green joints) and optional bbox on RGB image."""
    canvas = rgb_np.copy()
    h, w, _ = canvas.shape

    for lms in hands_list:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], (232, 237, 242), 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(canvas, (px, py), 4, box_color, -1, cv2.LINE_AA)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

    return canvas
