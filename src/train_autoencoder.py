"""Unit 2: Train Convolutional Autoencoder for Out-of-Distribution (No-Sign) detection."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "unified_dataset"
MODEL_DIR = PROJECT_ROOT / "models"

AE_SIZE = 64
BATCH_SIZE = 128
EPOCHS = 4


class GestureAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),   # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, latent_dim),
        )
        self.decoder_fc = nn.Linear(latent_dim, 64 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),  # 32x32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1),   # 64x64
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(torch.relu(self.decoder_fc(z)))
        return x_hat


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.Compose([
        transforms.Resize((AE_SIZE, AE_SIZE)),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=tf)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=tf)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=pin, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=pin, persistent_workers=True)

    model = GestureAutoencoder(latent_dim=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for imgs, _ in tqdm(train_loader, desc=f"AE Epoch {epoch}/{EPOCHS}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad()
            recon = model(imgs)
            loss = criterion(recon, imgs)
            loss.backward()
            optimizer.step()
            running += loss.item() * imgs.size(0)
        print(f"AE Epoch {epoch}/{EPOCHS} | train_mse={running / len(train_ds):.6f}")

    # Calibrate OOD threshold on validation hand gestures
    model.eval()
    val_errors = []
    with torch.no_grad():
        for imgs, _ in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            recon = model(imgs)
            mse_per_sample = ((recon - imgs) ** 2).mean(dim=(1, 2, 3))
            val_errors.extend(mse_per_sample.cpu().numpy().tolist())

    val_arr = np.array(val_errors)
    p99 = float(np.percentile(val_arr, 99))
    ood_threshold = round(p99 * 1.5, 6)  # 1.5x margin above 99th percentile valid hand gesture MSE

    # Verify OOD detection on random noise / blank frame
    with torch.no_grad():
        noise = torch.rand(1, 3, AE_SIZE, AE_SIZE, device=device)
        noise_mse = float(((model(noise) - noise) ** 2).mean().item())

    torch.save(model.state_dict(), MODEL_DIR / "gesture_autoencoder.pth")
    cfg = {
        "ae_size": AE_SIZE,
        "val_mse_mean": round(float(val_arr.mean()), 6),
        "val_mse_p99": round(p99, 6),
        "ood_threshold": ood_threshold,
        "noise_ood_mse": round(noise_mse, 6),
    }
    (MODEL_DIR / "ae_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved Autoencoder! Val p99 MSE={p99:.6f}, OOD threshold={ood_threshold:.6f}, Noise MSE={noise_mse:.6f}")


if __name__ == "__main__":
    main()
