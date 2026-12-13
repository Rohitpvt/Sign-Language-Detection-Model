"""Unit 4: Benchmark pre-trained CNN architectures (MobileNetV2 vs EfficientNet-B0 vs ResNet50)."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "unified_dataset"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMG_SIZE = 224
BATCH_SIZE = 64
SEED = 42


def get_loaders():
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=pin, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=pin, persistent_workers=True)
    return train_loader, test_loader, len(train_ds.classes)


def train_and_eval(arch_name: str, model: nn.Module, unfreeze_fn, train_loader, test_loader, device, skip_train: bool = False):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device.type == "cuda"

    if not skip_train:
        # Stage 1: Head (1 epoch)
        opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
        model.train()
        for imgs, labels in tqdm(train_loader, desc=f"{arch_name} Head", leave=False):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(imgs), labels)
            loss.backward()
            opt.step()

        # Stage 2: Fine-tune (2 epochs)
        unfreeze_fn(model)
        opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4, weight_decay=1e-4)
        for ep in range(2):
            model.train()
            for imgs, labels in tqdm(train_loader, desc=f"{arch_name} FT {ep+1}/2", leave=False):
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(imgs), labels)
                loss.backward()
                opt.step()

    # Evaluate accuracy & macro F1
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs).argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    # Measure single-image inference latency (webcam FPS)
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 50
    with torch.no_grad():
        for _ in range(iters):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / iters
    fps = round(1000.0 / ms_per_img, 1)

    return {
        "architecture": arch_name,
        "test_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "params_millions": params_m,
        "latency_ms": round(ms_per_img, 2),
        "webcam_fps": fps,
    }


def main():
    torch.manual_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, num_classes = get_loaders()

    results = []

    # 1. Existing trained MobileNetV2
    mnet = models.mobilenet_v2(weights=None)
    mnet.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(mnet.classifier[1].in_features, num_classes))
    mnet.load_state_dict(torch.load(MODEL_DIR / "mobilenetv2_isl.pth", map_location=device, weights_only=True))
    results.append(train_and_eval("MobileNetV2", mnet, lambda m: None, train_loader, test_loader, device, skip_train=True))

    # 2. EfficientNet-B0
    eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    for p in eff.features.parameters():
        p.requires_grad = False
    eff.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(eff.classifier[1].in_features, num_classes))
    results.append(train_and_eval(
        "EfficientNet-B0",
        eff,
        lambda m: [setattr(p, "requires_grad", True) for p in m.features[-3:].parameters()],
        train_loader,
        test_loader,
        device,
    ))

    # 3. ResNet50
    res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for p in res.parameters():
        p.requires_grad = False
    res.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(res.fc.in_features, num_classes))
    results.append(train_and_eval(
        "ResNet50",
        res,
        lambda m: [setattr(p, "requires_grad", True) for p in m.layer4.parameters()],
        train_loader,
        test_loader,
        device,
    ))

    (OUTPUT_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot benchmark comparison
    names = [r["architecture"] for r in results]
    accs = [r["test_accuracy"] * 100 for r in results]
    fps_vals = [r["webcam_fps"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    bars1 = ax1.bar(names, accs, color=["#2ca02c", "#1f77b4", "#ff7f0e"])
    ax1.set_ylim(90, 101)
    ax1.set_title("Test Accuracy Comparison (%)")
    ax1.set_ylabel("Accuracy (%)")
    for b, v in zip(bars1, accs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}%", ha="center", fontsize=9)

    bars2 = ax2.bar(names, fps_vals, color=["#2ca02c", "#1f77b4", "#ff7f0e"])
    ax2.set_title("Single-Image Inference Speed (FPS)")
    ax2.set_ylabel("Frames Per Second (FPS)")
    for b, v in zip(bars2, fps_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f} FPS", ha="center", fontsize=9)

    fig.suptitle("Unit 4: Foundational Pre-Trained Model Benchmarking", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_benchmark.png", dpi=200)
    plt.close(fig)

    for r in results:
        print(r)


if __name__ == "__main__":
    main()
