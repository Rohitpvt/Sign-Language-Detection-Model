"""Polish-train MobileNetV2 on unified ISL+ASL dataset and evaluate Hybrid Ensemble."""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from hybrid_predictor import load_landmark_mlp, predict_hybrid
from landmark_utils import create_hand_landmarker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "unified_dataset"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMG_SIZE = 224
BATCH_SIZE = 64
POLISH_EPOCHS = 8


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = json.loads((MODEL_DIR / "class_names.json").read_text(encoding="utf-8"))

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.82, 1.0)),
        transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=pin, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=pin, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=pin, persistent_workers=True)

    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(model.classifier[1].in_features, len(class_names)))
    model.load_state_dict(torch.load(MODEL_DIR / "mobilenetv2_isl.pth", map_location=device, weights_only=True))
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=POLISH_EPOCHS, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"

    best_val_acc, best_val_loss = 0.0, float("inf")
    best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    for ep in range(1, POLISH_EPOCHS + 1):
        model.train()
        tr_ok, tr_tot = 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"Polish {ep}/{POLISH_EPOCHS}", leave=False):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            tr_ok += int((logits.argmax(1) == labels).sum().item())
            tr_tot += int(labels.size(0))

        scheduler.step()
        model.eval()
        va_ok, va_tot, va_loss = 0, 0, 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    l = criterion(logits, labels)
                va_loss += float(l.item()) * labels.size(0)
                va_ok += int((logits.argmax(1) == labels).sum().item())
                va_tot += int(labels.size(0))

        va_acc = va_ok / va_tot
        va_loss /= va_tot
        print(f"[Polish {ep:02d}/{POLISH_EPOCHS}] train_acc={100*tr_ok/tr_tot:.2f}% | val_acc={100*va_acc:.2f}% | val_loss={va_loss:.4f}")
        if (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    te_ok, te_tot = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs).argmax(1)
            te_ok += int((preds == labels).sum().item())
            te_tot += int(labels.size(0))

    te_acc = te_ok / te_tot
    print(f"Polished MobileNetV2 Test Accuracy: {te_ok}/{te_tot} ({100*te_acc:.2f}%)")
    torch.save(best_state, MODEL_DIR / "mobilenetv2_isl.pth")

    # Update metrics.json
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["best_val_accuracy"] = round(best_val_acc, 4)
    metrics["test_accuracy"] = round(te_acc, 4)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
