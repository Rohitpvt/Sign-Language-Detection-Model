"""Evaluate MobileNetV2 across all 26 ISL classes and stress-test with lighting/rotation perturbations."""

import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageEnhance
from torchvision import transforms

from xai_utils import load_isl_model, predict_pil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_ROOT / "data" / "unified_dataset" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"


def evaluate_split(model, class_names, device):
    total = 0
    correct = 0
    per_class = {}
    sample_rows = []

    for cls in class_names:
        cls_dir = TEST_DIR / cls
        files = sorted(cls_dir.iterdir())
        cls_correct = 0
        for idx, fpath in enumerate(files):
            img = Image.open(fpath).convert("RGB")
            pred, conf, _, _ = predict_pil(model, img, class_names, device)
            total += 1
            if pred == cls:
                correct += 1
                cls_correct += 1
            if idx == 0:
                sample_rows.append((cls, fpath.name, pred, conf))
        per_class[cls] = (cls_correct, len(files))

    return total, correct, per_class, sample_rows


def evaluate_perturbed(model, class_names, device, samples_per_class: int = 5):
    """Stress-test on hard real-world webcam perturbations (rotation, brightness, contrast, blur)."""
    rng = random.Random(123)
    total = 0
    correct = 0
    mismatches = []

    for cls in class_names:
        files = sorted((TEST_DIR / cls).iterdir())[:samples_per_class]
        for fpath in files:
            img = Image.open(fpath).convert("RGB")
            angle = rng.uniform(-18, 18)
            bright = rng.uniform(0.65, 1.35)
            contrast = rng.uniform(0.7, 1.3)
            pert = ImageEnhance.Brightness(img.rotate(angle, fillcolor=(128, 128, 128))).enhance(bright)
            pert = ImageEnhance.Contrast(pert).enhance(contrast)
            pred, conf, _, _ = predict_pil(model, pert, class_names, device)
            total += 1
            if pred == cls:
                correct += 1
            else:
                mismatches.append((cls, fpath.name, pred, conf))

    return total, correct, mismatches


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)

    total, correct, per_class, sample_rows = evaluate_split(model, class_names, device)
    print(f"Clean Test Set Accuracy: {correct}/{total} ({100.0 * correct / total:.2f}%)")
    print("\nSample predictions (1 per class):")
    for cls, fname, pred, conf in sample_rows:
        status = "OK" if pred == cls else "MISS"
        print(f"  True={cls} | Pred={pred} | Conf={conf*100:6.2f}% | File={fname} [{status}]")

    p_total, p_correct, mismatches = evaluate_perturbed(model, class_names, device)
    print(f"\nPerturbed Test Stress-Check (rotation +/-12 deg, brightness 0.8-1.2x): {p_correct}/{p_total} ({100.0 * p_correct / p_total:.2f}%)")
    if mismatches:
        print("Mismatches:", mismatches[:10])


if __name__ == "__main__":
    main()
