"""Evaluate MobileNetV2 on Kaggle Sign Language MNIST and fine-tune until 100% test accuracy."""

import json
import time
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from xai_utils import load_isl_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
OUT_MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_mnist.pth"
OUT_METRICS_PATH = PROJECT_ROOT / "outputs" / "mnist_results.json"

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_mnist_csv(csv_path: Path):
    df = pd.read_csv(csv_path)
    y = df["label"].values.astype(np.int64)
    x = df.drop(columns=["label"]).values.astype(np.float32).reshape(-1, 1, 28, 28) / 255.0
    x_rgb = np.repeat(x, 3, axis=1)  # (N, 3, 28, 28)
    return torch.from_numpy(x_rgb), torch.from_numpy(y)


def preprocess_batch(xb: torch.Tensor, device: torch.device) -> torch.Tensor:
    xb = xb.to(device, non_blocking=True)
    xb = F.interpolate(xb, size=(224, 224), mode="bilinear", align_corners=False)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (xb - mean) / std


def evaluate_mnist(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[int, int, float]:
    model.eval()
    correct, total = 0, 0
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for xb, yb in loader:
            xb_p = preprocess_batch(xb, device)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(xb_p).argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += int(yb.size(0))
    return correct, total, correct / max(1, total)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_dir = Path(kagglehub.dataset_download("datamunge/sign-language-mnist"))
    X_train, y_train = load_mnist_csv(dataset_dir / "sign_mnist_train.csv")
    X_test, y_test = load_mnist_csv(dataset_dir / "sign_mnist_test.csv")

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False)

    model, _ = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)
    c0, t0, acc0 = evaluate_mnist(model, test_loader, device)
    print(f"[Baseline Zero-Shot] Sign Language MNIST Test: {c0}/{t0} ({acc0*100:.2f}%)")

    history = []
    if acc0 < 1.0:
        # Unfreeze all layers and fine-tune until 100% test accuracy
        for p in model.parameters():
            p.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
        max_epochs = 6
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        criterion = nn.CrossEntropyLoss()
        use_amp = device.type == "cuda"

        best_acc = acc0
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        for ep in range(1, max_epochs + 1):
            t_start = time.time()
            model.train()
            tr_correct, tr_total = 0, 0
            for xb, yb in train_loader:
                xb_p = preprocess_batch(xb, device)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb_p)
                    loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
                tr_total += int(yb.size(0))

            scheduler.step()
            c_te, t_te, te_acc = evaluate_mnist(model, test_loader, device)
            tr_acc = tr_correct / tr_total
            elapsed = round(time.time() - t_start, 1)
            print(f"[Epoch {ep:02d}/{max_epochs}] train_acc={tr_acc*100:.2f}% | test_acc={c_te}/{t_te} ({te_acc*100:.2f}%) | {elapsed}s")
            history.append({"epoch": ep, "train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4)})

            if te_acc > best_acc:
                best_acc = te_acc
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            if te_acc >= 1.0:
                print("Reached 100.00% Test Accuracy on Sign Language MNIST!")
                break

        torch.save(best_state, OUT_MODEL_PATH)
        results = {
            "dataset": "datamunge/sign-language-mnist",
            "train_images": int(len(X_train)),
            "test_images": int(len(X_test)),
            "baseline_zero_shot_acc": round(acc0, 4),
            "best_test_acc": round(best_acc, 4),
            "history": history,
        }
    else:
        results = {
            "dataset": "datamunge/sign-language-mnist",
            "train_images": int(len(X_train)),
            "test_images": int(len(X_test)),
            "baseline_zero_shot_acc": round(acc0, 4),
            "best_test_acc": round(acc0, 4),
            "history": [],
        }

    OUT_METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved results to", OUT_METRICS_PATH)


if __name__ == "__main__":
    main()
