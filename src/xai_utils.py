"""Explainable AI utilities: Grad-CAM, LIME, SHAP, Faithfulness, t-SNE, and Autoencoder OOD."""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn
from lime import lime_image
from PIL import Image
from skimage.segmentation import mark_boundaries
from sklearn.manifold import TSNE
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, load_class_names
from models_def import GestureAutoencoder, build_mobilenetv2

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_isl_model(model_path: Path, class_names_path: Path, device: torch.device):
    class_names = load_class_names(class_names_path)
    model = build_mobilenetv2(len(class_names), dropout=0.3, weights=None)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, class_names


def predict_pil(model: nn.Module, pil_img: Image.Image, class_names: list[str], device: torch.device):
    rgb_img = pil_img.convert("RGB")
    tensor = EVAL_TRANSFORM(rgb_img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    top_idx = int(np.argmax(probs))
    return class_names[top_idx], float(probs[top_idx]), probs, top_idx


def compute_gradcam(
    model: nn.Module,
    pil_img: Image.Image,
    target_class_idx: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Grad-CAM on the final convolutional block of MobileNetV2."""
    activations, gradients = [], []
    target_layer = model.features[-1]
    fwd_handle = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out))
    bwd_handle = target_layer.register_full_backward_hook(lambda m, gin, gout: gradients.append(gout[0]))

    try:
        rgb_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        tensor = EVAL_TRANSFORM(rgb_img).unsqueeze(0).to(device)
        model.zero_grad()
        logits = model(tensor)
        logits[0, target_class_idx].backward()

        act = activations[0].detach()[0]
        grad = gradients[0].detach()[0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(np.array(rgb_img, dtype=np.uint8), 0.55, heatmap_rgb, 0.45, 0)
        return overlay, cam_resized
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def compute_fast_cam(
    model: nn.Module,
    pil_img: Image.Image,
    target_class_idx: int,
    device: torch.device,
) -> np.ndarray:
    """Zero-backward Class Activation Map for real-time live webcam Grad-CAM overlay."""
    rgb_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    tensor = EVAL_TRANSFORM(rgb_img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.features(tensor)[0]
        weights = model.classifier[1].weight[target_class_idx].view(-1, 1, 1)
        cam = torch.relu((weights * feat).sum(dim=0)).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(np.array(rgb_img, dtype=np.uint8), 0.55, heatmap_rgb, 0.45, 0)


def compute_lime_explanation(
    model: nn.Module,
    pil_img: Image.Image,
    target_class_idx: int,
    device: torch.device,
    num_samples: int = 250,
) -> np.ndarray:
    """Compute LIME superpixel explanation highlighting positively contributing regions."""
    rgb_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(rgb_img, dtype=np.uint8)

    def batch_predict(images: np.ndarray) -> np.ndarray:
        tensors = torch.stack([EVAL_TRANSFORM(Image.fromarray(im.astype(np.uint8))) for im in images])
        with torch.no_grad():
            return torch.softmax(model(tensors.to(device)), dim=1).cpu().numpy()

    explainer = lime_image.LimeImageExplainer(random_state=42)
    explanation = explainer.explain_instance(
        img_np,
        batch_predict,
        top_labels=1,
        hide_color=0,
        num_samples=num_samples,
        batch_size=32,
        random_seed=42,
    )
    temp, mask = explanation.get_image_and_mask(
        target_class_idx,
        positive_only=True,
        num_features=6,
        hide_rest=False,
    )
    marked = mark_boundaries(temp / 255.0, mask, color=(0.0, 1.0, 0.2))
    return np.uint8(np.clip(marked, 0.0, 1.0) * 255)


def generate_tsne_plot(embeddings_npz: Path, class_names_path: Path, out_path: Path) -> None:
    """Project 1280-D MobileNetV2 test embeddings into 2D using t-SNE."""
    data = np.load(embeddings_npz)
    embeds, labels = data["embeddings"], data["labels"]
    class_names = load_class_names(class_names_path)

    coords = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(embeds)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    cmap = plt.get_cmap("tab20", len(class_names))
    for idx, cls in enumerate(class_names):
        mask = labels == idx
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.75, color=cmap(idx), label=cls)
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax.text(
            cx, cy, cls, fontsize=9, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.7, edgecolor="none"),
        )

    ax.set_title("t-SNE Latent Space of MobileNetV2 ISL Embeddings (Test Set)")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(ncol=3, fontsize=8, loc="best", frameon=True)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def compute_shap_explanation(
    model: nn.Module,
    pil_img: Image.Image,
    target_class_idx: int,
    device: torch.device,
    max_evals: int = 120,
) -> np.ndarray:
    """Compute SHAP PartitionExplainer spatial attribution overlay for the predicted sign."""
    rgb_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(rgb_img, dtype=np.uint8)

    def predict_fn(images: np.ndarray) -> np.ndarray:
        tensors = torch.stack([EVAL_TRANSFORM(Image.fromarray(im.astype(np.uint8))) for im in images])
        with torch.no_grad():
            return torch.softmax(model(tensors.to(device)), dim=1).cpu().numpy()

    masker = shap.maskers.Image("blur(32,32)", img_np.shape)
    explainer = shap.PartitionExplainer(predict_fn, masker)
    shap_values = explainer(img_np[np.newaxis, ...], max_evals=max_evals, outputs=[target_class_idx])

    vals = shap_values.values[0, ..., 0]
    attr = np.maximum(vals.sum(axis=-1), 0.0)
    if attr.max() > 0:
        attr = attr / attr.max()
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * attr), cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_np, 0.55, heatmap_rgb, 0.45, 0)


def evaluate_xai_faithfulness(
    model: nn.Module,
    pil_img: Image.Image,
    target_class_idx: int,
    cam_map: np.ndarray,
    device: torch.device,
    top_pct: float = 0.20,
) -> dict:
    """Measure confidence drop after masking the top salient Grad-CAM pixels."""
    rgb_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    orig_np = np.array(rgb_img, dtype=np.uint8)

    with torch.no_grad():
        conf_orig = float(torch.softmax(model(EVAL_TRANSFORM(rgb_img).unsqueeze(0).to(device)), dim=1)[0, target_class_idx].item())

    thresh = np.quantile(cam_map, 1.0 - top_pct)
    masked_np = orig_np.copy()
    masked_np[cam_map >= thresh] = orig_np.mean(axis=(0, 1)).astype(np.uint8)

    with torch.no_grad():
        conf_masked = float(
            torch.softmax(model(EVAL_TRANSFORM(Image.fromarray(masked_np)).unsqueeze(0).to(device)), dim=1)[0, target_class_idx].item()
        )

    return {
        "conf_original": round(conf_orig, 4),
        "conf_after_deletion": round(conf_masked, 4),
        "faithfulness_drop": round(max(0.0, conf_orig - conf_masked), 4),
    }


def load_autoencoder_ood(ae_path: Path, cfg_path: Path, device: torch.device):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ae = GestureAutoencoder(latent_dim=32).to(device)
    ae.load_state_dict(torch.load(ae_path, map_location=device, weights_only=True))
    ae.eval()
    return ae, cfg


def check_ood_gesture(ae: nn.Module, cfg: dict, pil_img: Image.Image, device: torch.device) -> tuple[bool, float, float]:
    size = int(cfg["ae_size"])
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    t = tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        mse = float(((ae(t) - t) ** 2).mean().item())
    threshold = float(cfg["ood_threshold"])
    return mse > threshold, mse, threshold
