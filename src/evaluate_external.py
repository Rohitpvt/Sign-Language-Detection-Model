"""Cross-dataset evaluation on Vishesta/Dataset/*/Original."""

import torch
from PIL import Image

from config import CLASS_NAMES_PATH, MODEL_PATH, PROJECT_ROOT
from xai_utils import load_isl_model, predict_pil

EXT_DIR = PROJECT_ROOT / "data" / "external_isl_2" / "Dataset"


def main():
    if not EXT_DIR.exists():
        print(f"External dataset directory not found: {EXT_DIR}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)

    total = 0
    correct = 0
    top3_correct = 0

    for cls in class_names:
        orig_dir = EXT_DIR / cls / "Original"
        if not orig_dir.exists():
            continue
        files = sorted([p for p in orig_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if not files:
            continue

        cls_ok = 0
        cls_top3 = 0
        pred_counts = {}

        for fpath in files:
            img = Image.open(fpath).convert("RGB")
            pred, conf, probs, _ = predict_pil(model, img, class_names, device)
            top3_preds = [class_names[i] for i in probs.argsort()[::-1][:3]]
            total += 1
            if pred == cls:
                correct += 1
                cls_ok += 1
            if cls in top3_preds:
                top3_correct += 1
                cls_top3 += 1
            pred_counts[pred] = pred_counts.get(pred, 0) + 1

        top_preds = sorted(pred_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"Class {cls}: Top-1={cls_ok}/{len(files)} ({100*cls_ok/len(files):5.1f}%) | Top-3={cls_top3}/{len(files)} | Top preds={top_preds}")

    if total == 0:
        print("No external images found.")
        return

    print(f"\nOverall External Top-1: {correct}/{total} ({100*correct/total:.2f}%)")
    print(f"Overall External Top-3: {top3_correct}/{total} ({100*top3_correct/total:.2f}%)")


if __name__ == "__main__":
    main()
