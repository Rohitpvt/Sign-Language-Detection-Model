"""FastAPI backend serving the Meridyn Precision Sign Language & XAI web UI."""

import base64
import io
import json
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

from fuzzy_gate import evaluate_fuzzy_gate
from sequence_emergency import compute_sequence_attention, contextualize_emergency_message
from xai_utils import (
    check_ood_gesture,
    compute_gradcam,
    compute_lime_explanation,
    compute_shap_explanation,
    evaluate_xai_faithfulness,
    load_autoencoder_ood,
    load_isl_model,
    predict_pil,
)

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
AE_PATH = PROJECT_ROOT / "models" / "gesture_autoencoder.pth"
AE_CFG_PATH = PROJECT_ROOT / "models" / "ae_config.json"
TEST_DIR = PROJECT_ROOT / "data" / "unified_dataset" / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(title="Meridyn Precision — Explainable Sign Language System")

if OUTPUT_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
if TEST_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(TEST_DIR)), name="samples")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL, CLASS_NAMES = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, DEVICE)
AE_MODEL, AE_CFG = (None, None)
if AE_PATH.exists() and AE_CFG_PATH.exists():
    AE_MODEL, AE_CFG = load_autoencoder_ood(AE_PATH, AE_CFG_PATH, DEVICE)


def _np_to_b64(rgb_arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr.astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_from_request(file_bytes: bytes | None, sample_letter: str | None, sample_name: str | None) -> Image.Image:
    if file_bytes:
        return Image.open(io.BytesIO(file_bytes)).convert("RGB")
    if sample_letter and sample_name:
        target = TEST_DIR / sample_letter / sample_name
        if target.exists():
            return Image.open(target).convert("RGB")
    raise ValueError("Provide an uploaded image or valid sample_letter + sample_name.")


@app.get("/")
def serve_home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/overview")
def get_overview():
    def _read_json(path: Path, default):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    return {
        "device": str(DEVICE),
        "classes": CLASS_NAMES,
        "metrics": _read_json(OUTPUT_DIR / "metrics.json", {}),
        "benchmark": _read_json(OUTPUT_DIR / "benchmark_results.json", []),
        "ae_config": AE_CFG or {},
        "faithfulness": _read_json(OUTPUT_DIR / "xai_faithfulness.json", {}),
    }


@app.get("/api/samples")
def get_samples(letter: str = "H", limit: int = 12):
    cls_dir = TEST_DIR / letter.upper()
    if not cls_dir.exists():
        return {"letter": letter.upper(), "files": []}
    files = sorted([p.name for p in cls_dir.iterdir() if p.is_file()])[:limit]
    return {
        "letter": letter.upper(),
        "files": [{"name": name, "url": f"/samples/{letter.upper()}/{name}"} for name in files],
    }


@app.post("/api/predict")
async def api_predict(
    file: UploadFile | None = File(default=None),
    sample_letter: str | None = Form(default=None),
    sample_name: str | None = Form(default=None),
    streak_ratio: float = Form(default=1.0),
    enable_ood: bool = Form(default=True),
    with_gradcam: bool = Form(default=False),
):
    raw = await file.read() if file is not None else None
    pil_img = _pil_from_request(raw, sample_letter, sample_name)

    is_ood, mse, thresh = (False, 0.0, 0.0)
    if enable_ood and AE_MODEL is not None:
        is_ood, mse, thresh = check_ood_gesture(AE_MODEL, AE_CFG, pil_img, DEVICE)

    pred_label, conf, probs, pred_idx = predict_pil(MODEL, pil_img, CLASS_NAMES, DEVICE)
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [{"label": CLASS_NAMES[i], "prob": round(float(probs[i]), 4)} for i in top3_idx]

    fuzzy_score, fuzzy_decision = evaluate_fuzzy_gate(conf, streak_ratio)
    resp = {
        "pred_label": pred_label,
        "confidence": round(conf, 4),
        "top3": top3,
        "is_ood": is_ood,
        "mse": round(mse, 6),
        "threshold": round(thresh, 6),
        "fuzzy_score": round(fuzzy_score, 4),
        "fuzzy_decision": fuzzy_decision,
    }
    if with_gradcam and not is_ood:
        gradcam_rgb, _ = compute_gradcam(MODEL, pil_img, pred_idx, DEVICE)
        resp["gradcam_b64"] = _np_to_b64(gradcam_rgb)
    return resp


@app.post("/api/explain")
async def api_explain(
    file: UploadFile | None = File(default=None),
    sample_letter: str | None = Form(default=None),
    sample_name: str | None = Form(default=None),
    run_lime: bool = Form(default=True),
    run_shap: bool = Form(default=True),
):
    raw = await file.read() if file is not None else None
    pil_img = _pil_from_request(raw, sample_letter, sample_name)
    pred_label, conf, _, pred_idx = predict_pil(MODEL, pil_img, CLASS_NAMES, DEVICE)

    orig_b64 = _np_to_b64(np.array(pil_img.resize((224, 224)), dtype=np.uint8))
    gradcam_rgb, cam_map = compute_gradcam(MODEL, pil_img, pred_idx, DEVICE)
    faith = evaluate_xai_faithfulness(MODEL, pil_img, pred_idx, cam_map, DEVICE)

    result = {
        "pred_label": pred_label,
        "confidence": round(conf, 4),
        "orig_b64": orig_b64,
        "gradcam_b64": _np_to_b64(gradcam_rgb),
        "faithfulness": faith,
    }
    if run_lime:
        lime_rgb = compute_lime_explanation(MODEL, pil_img, pred_idx, DEVICE, num_samples=160)
        result["lime_b64"] = _np_to_b64(lime_rgb)
    if run_shap:
        shap_rgb = compute_shap_explanation(MODEL, pil_img, pred_idx, DEVICE, max_evals=80)
        result["shap_b64"] = _np_to_b64(shap_rgb)
    return JSONResponse(result)


@app.post("/api/emergency")
async def api_emergency(
    message: str = Form(default=""),
    api_key: str | None = Form(default=None),
):
    ctx = contextualize_emergency_message(message, api_key=api_key or None)
    attn = compute_sequence_attention(message)
    return {"context": ctx, "attention": [{"char": ch, "weight": w} for ch, w in attn]}
