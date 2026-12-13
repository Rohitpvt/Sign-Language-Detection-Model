"""End-to-end test of the upgraded Sign Language + Autoencoder OOD + Fuzzy + Sequence pipeline."""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from fuzzy_gate import evaluate_fuzzy_gate
from sequence_emergency import compute_sequence_attention, contextualize_emergency_message
from xai_utils import check_ood_gesture, load_autoencoder_ood, load_isl_model, predict_pil

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
AE_PATH = PROJECT_ROOT / "models" / "gesture_autoencoder.pth"
AE_CFG_PATH = PROJECT_ROOT / "models" / "ae_config.json"
TEST_DIR = PROJECT_ROOT / "data" / "unified_dataset" / "test"
ASL_DIR = PROJECT_ROOT / "data" / "external_isl_2" / "Dataset"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)
    ae, ae_cfg = load_autoencoder_ood(AE_PATH, AE_CFG_PATH, device)

    # 1. Test Unified Test Set (1,612 images) + Autoencoder OOD Pass Rate
    total, correct, ood_flagged = 0, 0, 0
    for cls in class_names:
        for fpath in sorted((TEST_DIR / cls).iterdir()):
            img = Image.open(fpath).convert("RGB")
            is_ood, _, _ = check_ood_gesture(ae, ae_cfg, img, device)
            pred, conf, _, _ = predict_pil(model, img, class_names, device)
            total += 1
            if is_ood:
                ood_flagged += 1
            if pred == cls:
                correct += 1
    print(f"[1] Unified Test Set: Accuracy={correct}/{total} ({100*correct/total:.2f}%) | Valid-Gesture OOD Pass Rate={total-ood_flagged}/{total} ({100*(total-ood_flagged)/total:.2f}%)")

    # 2. Test 1-Handed ASL Dataset (208 images) + OOD Pass Rate
    asl_total, asl_top1, asl_top3, asl_ood = 0, 0, 0, 0
    for cls in class_names:
        orig = ASL_DIR / cls / "Original"
        if not orig.exists():
            continue
        for fpath in sorted(orig.iterdir()):
            if fpath.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = Image.open(fpath).convert("RGB")
            is_ood, _, _ = check_ood_gesture(ae, ae_cfg, img, device)
            pred, conf, probs, _ = predict_pil(model, img, class_names, device)
            top3 = [class_names[i] for i in probs.argsort()[::-1][:3]]
            asl_total += 1
            if is_ood:
                asl_ood += 1
            if pred == cls:
                asl_top1 += 1
            if cls in top3:
                asl_top3 += 1
    print(f"[2] 1-Handed ASL Set: Top-1={asl_top1}/{asl_total} ({100*asl_top1/asl_total:.2f}%) | Top-3={asl_top3}/{asl_total} ({100*asl_top3/asl_total:.2f}%) | OOD Pass={asl_total-asl_ood}/{asl_total}")

    # 3. Test Synthetic Non-Hand OOD Images (50 random 64x64 noise frames)
    rng = np.random.default_rng(42)
    ood_rejected = 0
    for _ in range(50):
        noise_arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        noise_img = Image.fromarray(noise_arr)
        is_ood, _, _ = check_ood_gesture(ae, ae_cfg, noise_img, device)
        if is_ood:
            ood_rejected += 1
    print(f"[3] Non-Hand OOD Rejection Test: {ood_rejected}/50 ({100*ood_rejected/50:.1f}%) rejected")

    # 4. Test Fuzzy Gate + Sequence Emergency Contextualizer
    s1, d1 = evaluate_fuzzy_gate(confidence=0.95, streak_ratio=1.0)
    s2, d2 = evaluate_fuzzy_gate(confidence=0.55, streak_ratio=0.4)
    ctx = contextualize_emergency_message("HELP")
    attn = compute_sequence_attention("HELP")
    print(f"[4] Fuzzy Gate: high-steady=({s1:.2f}, {d1}) | low-short=({s2:.2f}, {d2})")
    print(f"[5] Emergency Contextualizer ('HELP'): severity={ctx['severity']} | EN='{ctx['english']}' | attn={attn}")


if __name__ == "__main__":
    main()
