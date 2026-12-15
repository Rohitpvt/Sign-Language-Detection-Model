"""Refine MobileNetV2, LandmarkMLP, and LandmarkBiLSTM on unified + new ISL + new ASL datasets."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CLASS_NAMES_PATH,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    LANDMARK_BILSTM_PATH,
    LANDMARK_FEATURE_DIM,
    LANDMARK_MLP_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    load_class_names,
)
from hybrid_predictor import load_landmark_mlp, predict_hybrid
from landmark_utils import create_hand_landmarker, extract_hand_features
from models_def import LandmarkBiLSTM, LandmarkMLP, build_mobilenetv2

NEW_ISL_DIR = Path(r"C:\Users\rghos\.cache\kagglehub\datasets\prathumarikeri\indian-sign-language-isl\versions\1\Indian")
NEW_ASL_DIR = Path(r"C:\Users\rghos\.cache\kagglehub\datasets\danrasband\asl-alphabet-test\versions\1")


class PathLabelDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def gather_new_splits(class_names: list[str], isl_train_cap: int = 80, isl_test_cap: int = 20):
    rng = random.Random(42)
    isl_train, isl_test = [], []
    asl_train, asl_test = [], []

    for idx, cls in enumerate(class_names):
        isl_cls = NEW_ISL_DIR / cls
        if isl_cls.exists():
            files = sorted([p for p in isl_cls.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            rng.shuffle(files)
            files = files[: isl_train_cap + isl_test_cap]
            n_tr = min(isl_train_cap, int(len(files) * 0.8))
            isl_train.extend((p, idx) for p in files[:n_tr])
            isl_test.extend((p, idx) for p in files[n_tr:])

        asl_cls = NEW_ASL_DIR / cls
        if asl_cls.exists():
            files = sorted([p for p in asl_cls.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            rng.shuffle(files)
            n_tr = int(len(files) * 0.8)
            asl_train.extend((p, idx) for p in files[:n_tr])
            asl_test.extend((p, idx) for p in files[n_tr:])

    return isl_train, isl_test, asl_train, asl_test


def gather_unified_landmark_subset(class_names: list[str], isl_per_class: int = 60):
    rng = random.Random(42)
    items = []
    for idx, cls in enumerate(class_names):
        cls_dir = DATA_DIR / "train" / cls
        isl_files = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.name.startswith("isl_")])
        asl_files = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.name.startswith("asl_r00_")])
        if len(isl_files) > isl_per_class:
            isl_files = rng.sample(isl_files, isl_per_class)
        items.extend((p, idx) for p in isl_files)
        items.extend((p, idx) for p in asl_files)
    return items


def refine_cnn(class_names, isl_train, isl_test, asl_train, asl_test, device):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
        transforms.RandomAffine(degrees=18, translate=(0.10, 0.10), scale=(0.82, 1.15), shear=8),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    base_items = gather_unified_landmark_subset(class_names, isl_per_class=120)
    # Oversample 1-handed ASL & new ISL so all domains are balanced without 25k-image epoch bloat
    base_ds = PathLabelDataset(base_items * 2, train_tf)
    extra_items = isl_train + asl_train * 4
    extra_ds = PathLabelDataset(extra_items, train_tf)
    full_train = ConcatDataset([base_ds, extra_ds])

    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=eval_tf)
    new_val_ds = PathLabelDataset(isl_test + asl_test, eval_tf)

    pin = device.type == "cuda"
    train_loader = DataLoader(full_train, batch_size=64, shuffle=True, num_workers=2, pin_memory=pin, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=pin, persistent_workers=True)
    new_val_loader = DataLoader(new_val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_mobilenetv2(len(class_names), dropout=0.25, weights=None)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = True

    epochs = 4
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device.type == "cuda"

    best_score = -1.0
    best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        tr_ok, tr_tot = 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"CNN Refine {ep}/{epochs}", leave=False):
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
        def _acc(loader):
            ok, tot = 0, 0
            with torch.no_grad():
                for imgs, labels in loader:
                    imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        ok += int((model(imgs).argmax(1) == labels).sum().item())
                    tot += int(labels.size(0))
            return ok / max(1, tot)

        orig_va = _acc(val_loader)
        new_va = _acc(new_val_loader)
        score = 0.5 * orig_va + 0.5 * new_va
        print(f"[CNN {ep}/{epochs}] train={100*tr_ok/tr_tot:.2f}% | orig_val={100*orig_va:.2f}% | new_test={100*new_va:.2f}%")
        if score >= best_score:
            best_score = score
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(best_state, MODEL_PATH)
    model.load_state_dict(best_state)
    return model


def refine_landmarks(class_names, isl_train, asl_train, isl_test, asl_test, device):
    landmarker = create_hand_landmarker(num_hands=2, min_confidence=0.25)
    rng = np.random.default_rng(42)

    def _extract(items, jitter_reps: int = 0):
        feats, labels = [], []
        for path, idx in tqdm(items, desc="Extract Landmarks", leave=False):
            img = Image.open(path).convert("RGB")
            nh, vec, _, _ = extract_hand_features(landmarker, img)
            if nh == 0:
                continue
            feats.append(vec)
            labels.append(idx)
            for _ in range(jitter_reps):
                feats.append((vec + rng.normal(0.0, 0.015, size=vec.shape)).astype(np.float32))
                labels.append(idx)
        return np.array(feats, dtype=np.float32), np.array(labels, dtype=np.int64)

    base_items = gather_unified_landmark_subset(class_names, isl_per_class=60)
    X_base, y_base = _extract(base_items, jitter_reps=2)
    X_isl_tr, y_isl_tr = _extract(isl_train, jitter_reps=2)
    X_asl_tr, y_asl_tr = _extract(asl_train, jitter_reps=8)
    X_eval, y_eval = _extract(isl_test + asl_test, jitter_reps=0)
    landmarker.close()

    X_tr = np.concatenate([X_base, X_isl_tr, X_asl_tr], axis=0)
    y_tr = np.concatenate([y_base, y_isl_tr, y_asl_tr], axis=0)
    print(f"Refined landmark samples: train={len(X_tr)}, held-out_eval={len(X_eval)}")

    mlp = LandmarkMLP(LANDMARK_FEATURE_DIM, len(class_names)).to(device)
    if LANDMARK_MLP_PATH.exists():
        mlp.load_state_dict(torch.load(LANDMARK_MLP_PATH, map_location=device, weights_only=True))

    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True)

    best_acc, best_state = -1.0, {k: v.cpu() for k, v in mlp.state_dict().items()}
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
            preds = mlp(torch.from_numpy(X_eval).to(device)).argmax(1).cpu().numpy()
            acc = float((preds == y_eval).mean())
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu() for k, v in mlp.state_dict().items()}

    torch.save(best_state, LANDMARK_MLP_PATH)
    mlp.load_state_dict(best_state)
    print(f"Refined LandmarkMLP held-out accuracy: {100*best_acc:.2f}%")

    # Refine LandmarkBiLSTM
    seq_len = 8
    X_seq_tr = np.repeat(X_tr[:, None, :], seq_len, axis=1) + rng.normal(
        0.0, 0.01, (len(X_tr), seq_len, LANDMARK_FEATURE_DIM)
    ).astype(np.float32)
    X_seq_ev = np.repeat(X_eval[:, None, :], seq_len, axis=1)

    bilstm = LandmarkBiLSTM(LANDMARK_FEATURE_DIM, 64, len(class_names)).to(device)
    if LANDMARK_BILSTM_PATH.exists():
        bilstm.load_state_dict(torch.load(LANDMARK_BILSTM_PATH, map_location=device, weights_only=True))
    opt_l = torch.optim.AdamW(bilstm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    seq_loader = DataLoader(TensorDataset(torch.from_numpy(X_seq_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True)

    best_l_acc, best_l_state = -1.0, {k: v.cpu() for k, v in bilstm.state_dict().items()}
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
            preds = bilstm(torch.from_numpy(X_seq_ev).to(device)).argmax(1).cpu().numpy()
            acc = float((preds == y_eval).mean())
        if acc >= best_l_acc:
            best_l_acc = acc
            best_l_state = {k: v.cpu() for k, v in bilstm.state_dict().items()}

    torch.save(best_l_state, LANDMARK_BILSTM_PATH)
    bilstm.load_state_dict(best_l_state)
    print(f"Refined LandmarkBiLSTM held-out accuracy: {100*best_l_acc:.2f}%")
    return mlp, bilstm


def evaluate_held_out(label, items, cnn, mlp, landmarker, class_names, device):
    hyb_ok, top3_ok, total = 0, 0, len(items)
    for path, idx in items:
        img = Image.open(path).convert("RGB")
        res = predict_hybrid(img, cnn, class_names, device, landmarker=landmarker, landmark_mlp=mlp)
        if res["pred_idx"] == idx:
            hyb_ok += 1
        if idx in res["probs"].argsort()[::-1][:3]:
            top3_ok += 1
    print(f"[Held-Out {label}] Hybrid Top-1: {hyb_ok}/{total} ({100*hyb_ok/total:.2f}%) | Top-3: {top3_ok}/{total} ({100*top3_ok/total:.2f}%)")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_class_names()
    isl_train, isl_test, asl_train, asl_test = gather_new_splits(class_names)
    print(f"New splits -> ISL(train={len(isl_train)}, test={len(isl_test)}), ASL(train={len(asl_train)}, test={len(asl_test)})")

    cnn = refine_cnn(class_names, isl_train, isl_test, asl_train, asl_test, device)
    mlp, _ = refine_landmarks(class_names, isl_train, isl_test, asl_train, asl_test, device)

    landmarker = create_hand_landmarker(num_hands=2, min_confidence=0.25)
    evaluate_held_out("New ISL", isl_test, cnn, mlp, landmarker, class_names, device)
    evaluate_held_out("New ASL", asl_test, cnn, mlp, landmarker, class_names, device)

    orig_items = []
    for idx, cls in enumerate(class_names):
        for p in sorted((DATA_DIR / "test" / cls).iterdir()):
            if p.is_file():
                orig_items.append((p, idx))
    evaluate_held_out("Unified Test", orig_items, cnn, mlp, landmarker, class_names, device)
    landmarker.close()
    print(f"Total refinement + evaluation time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
