"""Generate XAI report snapshots (Grad-CAM, LIME, SHAP, Faithfulness, and t-SNE)."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from PIL import Image

from xai_utils import (
    compute_gradcam,
    compute_lime_explanation,
    compute_shap_explanation,
    evaluate_xai_faithfulness,
    generate_tsne_plot,
    load_isl_model,
    predict_pil,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "unified_dataset" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)

    # 1. t-SNE Latent Space plot (Unit 2)
    generate_tsne_plot(
        OUTPUT_DIR / "test_embeddings.npz",
        CLASS_NAMES_PATH,
        OUTPUT_DIR / "tsne_latent_space.png",
    )
    print("Saved tsne_latent_space.png")

    # 2. Grad-CAM + LIME + SHAP + Faithfulness for emergency keyword "H-E-L-P"
    sample_letters = ["H", "E", "L", "P"]
    fig, axes = plt.subplots(len(sample_letters), 4, figsize=(13.5, 13))
    faithfulness_scores = {}

    for row, letter in enumerate(sample_letters):
        img_path = sorted((DATA_DIR / letter).iterdir())[0]
        pil_img = Image.open(img_path).convert("RGB")
        pred_label, conf, _, pred_idx = predict_pil(model, pil_img, class_names, device)
        gradcam_rgb, cam_map = compute_gradcam(model, pil_img, pred_idx, device)
        lime_rgb = compute_lime_explanation(model, pil_img, pred_idx, device, num_samples=200)
        shap_rgb = compute_shap_explanation(model, pil_img, pred_idx, device, max_evals=100)
        faith = evaluate_xai_faithfulness(model, pil_img, pred_idx, cam_map, device)
        faithfulness_scores[letter] = faith

        axes[row, 0].imshow(pil_img.resize((224, 224)))
        axes[row, 0].set_title(f"Input: '{letter}'", fontsize=10)
        axes[row, 1].imshow(gradcam_rgb)
        axes[row, 1].set_title(f"Grad-CAM (Pred: {pred_label}, {conf*100:.1f}%)", fontsize=9.5)
        axes[row, 2].imshow(lime_rgb)
        axes[row, 2].set_title("LIME Superpixels", fontsize=10)
        axes[row, 3].imshow(shap_rgb)
        axes[row, 3].set_title(f"SHAP (Drop: {faith['faithfulness_drop']*100:.1f}%)", fontsize=9.5)

        for col in range(4):
            axes[row, col].axis("off")

    (OUTPUT_DIR / "xai_faithfulness.json").write_text(json.dumps(faithfulness_scores, indent=2), encoding="utf-8")
    fig.suptitle("Explainable AI Snapshots: Grad-CAM, LIME & SHAP for 'H-E-L-P'", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "xai_help_snapshots.png", dpi=200)
    plt.close(fig)
    print("Saved xai_help_snapshots.png and xai_faithfulness.json")


if __name__ == "__main__":
    main()
