"""Extract MediaPipe 21-keypoint hand landmarks and train LandmarkMLP + BiLSTM."""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from landmark_utils import FEATURE_DIM, create_hand_landmarker, extract_hand_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "unified_dataset"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


class LandmarkMLP(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, num_classes: int = 26):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class LandmarkBiLSTM(nn.Module):
    """Unit 2: Temporal Sequence Bi-LSTM over sliding window of hand landmark frames."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 64, num_classes: int = 26):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x_seq):
        out, _ = self.lstm(x_seq)  # (B, T, 2*H)
        return self.head(out[:, -1, :])


def extract_split(landmarker, split_dir: Path, class_names: list[str], is_train: bool):
    feats, labels = [], []
    rng = np.random.default_rng(42)

    for idx, cls in enumerate(tqdm(class_names, desc=f"Extract {split_dir.name}")):
        cls_dir = split_dir / cls
        for fpath in sorted(cls_dir.iterdir()):
            if not fpath.is_file():
                continue
            # Skip duplicate oversampled ASL copies; we augment landmark vectors directly in memory
            if is_train and fpath.name.startswith("asl_r") and not fpath.name.startswith("asl_r00_"):
                continue
            img = Image.open(fpath).convert("RGB")
            num_hands, vec, _, _ = extract_hand_features(landmarker, img)
            if num_hands == 0:
                continue
            feats.append(vec)
            labels.append(idx)
            if is_train and fpath.name.startswith("asl_r00_"):
                for _ in range(25):
                    jitter = vec + rng.normal(0.0, 0.015, size=vec.shape).astype(np.float32)
                    feats.append(jitter)
                    labels.append(idx)

    return np.array(feats, dtype=np.float32), np.array(labels, dtype=np.int64)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    landmarker = create_hand_landmarker(num_hands=2, min_confidence=0.25)
    t0 = time.time()
    X_train, y_train = extract_split(landmarker, DATA_DIR / "train", class_names, is_train=True)
    X_val, y_val = extract_split(landmarker, DATA_DIR / "val", class_names, is_train=False)
    X_test, y_test = extract_split(landmarker, DATA_DIR / "test", class_names, is_train=False)
    landmarker.close()
    print(f"Extracted landmarks in {time.time()-t0:.1f}s -> train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # 1. Train LandmarkMLP
    mlp = LandmarkMLP(FEATURE_DIM, len(class_names)).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=256, shuffle=True)

    best_val_acc, best_state = 0.0, None
    for ep in range(1, 36):
        mlp.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(mlp(xb), yb)
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            val_preds = mlp(torch.from_numpy(X_val).to(device)).argmax(dim=1).cpu().numpy()
            val_acc = float((val_preds == y_val).mean())
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        test_preds = mlp(torch.from_numpy(X_test).to(device)).argmax(dim=1).cpu().numpy()
        mlp_test_acc = float((test_preds == y_test).mean())
    torch.save(best_state, MODEL_DIR / "landmark_mlp.pth")

    # 2. Train Temporal LandmarkBiLSTM (8-frame sliding windows)
    rng = np.random.default_rng(7)
    seq_len = 8
    X_seq_tr = np.repeat(X_train[:, None, :], seq_len, axis=1) + rng.normal(0.0, 0.01, (len(X_train), seq_len, FEATURE_DIM)).astype(np.float32)
    X_seq_te = np.repeat(X_test[:, None, :], seq_len, axis=1)

    bilstm = LandmarkBiLSTM(FEATURE_DIM, 64, len(class_names)).to(device)
    opt_l = torch.optim.AdamW(bilstm.parameters(), lr=2e-3, weight_decay=1e-4)
    seq_loader = DataLoader(TensorDataset(torch.from_numpy(X_seq_tr), torch.from_numpy(y_train)), batch_size=256, shuffle=True)

    for ep in range(1, 21):
        bilstm.train()
        for xb, yb in seq_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_l.zero_grad()
            loss = crit(bilstm(xb), yb)
            loss.backward()
            opt_l.step()

    bilstm.eval()
    with torch.no_grad():
        lstm_preds = bilstm(torch.from_numpy(X_seq_te).to(device)).argmax(dim=1).cpu().numpy()
        lstm_test_acc = float((lstm_preds == y_test).mean())
    torch.save(bilstm.state_dict(), MODEL_DIR / "landmark_bilstm.pth")

    metrics = {
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "landmark_mlp_val_acc": round(best_val_acc, 4),
        "landmark_mlp_test_acc": round(mlp_test_acc, 4),
        "landmark_bilstm_test_acc": round(lstm_test_acc, 4),
    }
    (OUTPUT_DIR / "landmark_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Landmark Models Trained:", metrics)


if __name__ == "__main__":
    main()
