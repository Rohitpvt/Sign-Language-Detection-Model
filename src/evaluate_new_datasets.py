"""Evaluate MobileNetV2, LandmarkMLP, LandmarkBiLSTM, Hybrid Ensemble, and Autoencoder OOD on new ISL & ASL datasets."""

import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    AE_CFG_PATH,
    AE_PATH,
    CLASS_NAMES_PATH,
    LANDMARK_BILSTM_PATH,
    LANDMARK_FEATURE_DIM,
    LANDMARK_MLP_PATH,
    MODEL_PATH,
)
from hybrid_predictor import load_landmark_mlp, predict_hybrid
from landmark_utils import create_hand_landmarker, extract_hand_features
from models_def import LandmarkBiLSTM
from xai_utils import check_ood_gesture, load_autoencoder_ood, load_isl_model, predict_pil

ISL_DIR = Path(r"C:\Users\rghos\.cache\kagglehub\datasets\prathumarikeri\indian-sign-language-isl\versions\1\Indian")
ASL_DIR = Path(r"C:\Users\rghos\.cache\kagglehub\datasets\danrasband\asl-alphabet-test\versions\1")
SAMPLES_PER_CLASS = 15


def eval_dataset(name: str, root: Path, models_bundle: dict, device: torch.device):
    if not root.exists():
        print(f"[{name}] Missing directory: {root}")
        return

    rng = random.Random(42)
    class_names = models_bundle["class_names"]
    cnn = models_bundle["cnn"]
    mlp = models_bundle["mlp"]
    bilstm = models_bundle["bilstm"]
    ae = models_bundle["ae"]
    ae_cfg = models_bundle["ae_cfg"]
    landmarker = models_bundle["landmarker"]

    total = 0
    cnn_ok = 0
    hyb_ok = 0
    hyb_top3 = 0
    ood_pass = 0
    hand_detected = 0
    mlp_ok = 0
    lstm_ok = 0

    for cls in class_names:
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        files = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if len(files) > SAMPLES_PER_CLASS:
            files = rng.sample(files, SAMPLES_PER_CLASS)

        for fpath in files:
            img = Image.open(fpath).convert("RGB")
            total += 1

            pred_cnn, _, _, _ = predict_pil(cnn, img, class_names, device)
            if pred_cnn == cls:
                cnn_ok += 1

            res = predict_hybrid(img, cnn, class_names, device, landmarker=landmarker, landmark_mlp=mlp)
            top3 = [class_names[i] for i in res["probs"].argsort()[::-1][:3]]
            if res["pred_label"] == cls:
                hyb_ok += 1
            if cls in top3:
                hyb_top3 += 1

            is_ood, _, _ = check_ood_gesture(ae, ae_cfg, res["crop_pil"], device)
            if not is_ood:
                ood_pass += 1

            if res["num_hands"] > 0 and res["lm_vec"] is not None:
                hand_detected += 1
                lm_vec = res["lm_vec"]
                with torch.no_grad():
                    t_lm = torch.from_numpy(lm_vec).unsqueeze(0).to(device)
                    p_mlp = int(mlp(t_lm).argmax(dim=1).item())
                    t_seq = torch.from_numpy(np.repeat(lm_vec[None, None, :], 8, axis=1)).to(device)
                    p_lstm = int(bilstm(t_seq).argmax(dim=1).item())
                if class_names[p_mlp] == cls:
                    mlp_ok += 1
                if class_names[p_lstm] == cls:
                    lstm_ok += 1

    print(f"\n=== {name} ({total} images, up to {SAMPLES_PER_CLASS}/class) ===")
    print(f"  MobileNetV2 (Raw Image)   : {cnn_ok}/{total} ({100*cnn_ok/total:.2f}%)")
    print(f"  Hybrid Ensemble (Top-1)   : {hyb_ok}/{total} ({100*hyb_ok/total:.2f}%)")
    print(f"  Hybrid Ensemble (Top-3)   : {hyb_top3}/{total} ({100*hyb_top3/total:.2f}%)")
    print(f"  MediaPipe Hand Detection  : {hand_detected}/{total} ({100*hand_detected/total:.2f}%)")
    if hand_detected:
        print(f"  LandmarkMLP (on detected) : {mlp_ok}/{hand_detected} ({100*mlp_ok/hand_detected:.2f}%)")
        print(f"  LandmarkBiLSTM (detected) : {lstm_ok}/{hand_detected} ({100*lstm_ok/hand_detected:.2f}%)")
    print(f"  Autoencoder OOD Pass Rate : {ood_pass}/{total} ({100*ood_pass/total:.2f}%)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)
    mlp = load_landmark_mlp(LANDMARK_MLP_PATH, len(class_names), device)
    bilstm = LandmarkBiLSTM(LANDMARK_FEATURE_DIM, 64, len(class_names)).to(device)
    bilstm.load_state_dict(torch.load(LANDMARK_BILSTM_PATH, map_location=device, weights_only=True))
    bilstm.eval()
    ae, ae_cfg = load_autoencoder_ood(AE_PATH, AE_CFG_PATH, device)
    landmarker = create_hand_landmarker(num_hands=2, min_confidence=0.25)

    bundle = {
        "class_names": class_names,
        "cnn": cnn,
        "mlp": mlp,
        "bilstm": bilstm,
        "ae": ae,
        "ae_cfg": ae_cfg,
        "landmarker": landmarker,
    }
    eval_dataset("New ISL (prathumarikeri/indian-sign-language-isl)", ISL_DIR, bundle, device)
    eval_dataset("New ASL (danrasband/asl-alphabet-test)", ASL_DIR, bundle, device)
    landmarker.close()


if __name__ == "__main__":
    main()
