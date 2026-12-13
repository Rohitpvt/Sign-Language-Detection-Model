"""FastAPI backend serving the Meridyn Precision Sign Language & XAI web UI."""

import base64
import io
import json
import sys
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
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
    if _LAST_ROI_PIL is not None:
        return _LAST_ROI_PIL
    raise ValueError("Provide an uploaded image or valid sample_letter + sample_name.")


@app.get("/")
def serve_home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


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


SERVER_LIVE_STATE = {
    "running": False,
    "pred_label": "--",
    "confidence": 0.0,
    "top3": [],
    "is_ood": False,
    "mse": 0.0,
    "threshold": 0.0,
    "fuzzy_score": 0.0,
    "fuzzy_decision": "REJECT",
    "error": None,
}
_LAST_ROI_PIL = None


@app.get("/api/live_state")
def get_live_state():
    return SERVER_LIVE_STATE


@app.post("/api/video_stop")
def stop_video_feed():
    SERVER_LIVE_STATE["running"] = False
    return {"stopped": True}


@app.get("/api/video_feed")
def video_feed(cam_index: int = 0, enable_ood: bool = True, with_gradcam: bool = False):
    """Server-side OpenCV MJPEG stream fallback when browser getUserMedia is unavailable."""
    SERVER_LIVE_STATE["running"] = True
    SERVER_LIVE_STATE["error"] = None

    def generate():
        global _LAST_ROI_PIL
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            SERVER_LIVE_STATE["error"] = f"Cannot open camera index {cam_index}"
            SERVER_LIVE_STATE["running"] = False
            return

        streak_label = None
        streak_count = 0
        try:
            while SERVER_LIVE_STATE["running"]:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                box_size = int(min(h, w) * 0.62)
                x1, y1 = (w - box_size) // 2, (h - box_size) // 2
                x2, y2 = x1 + box_size, y1 + box_size

                crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                crop_pil = Image.fromarray(crop_rgb)
                _LAST_ROI_PIL = crop_pil

                is_ood, mse, thresh = (False, 0.0, 0.0)
                if enable_ood and AE_MODEL is not None:
                    is_ood, mse, thresh = check_ood_gesture(AE_MODEL, AE_CFG, crop_pil, DEVICE)

                pred_label, conf, probs, pred_idx = predict_pil(MODEL, crop_pil, CLASS_NAMES, DEVICE)
                top3_idx = np.argsort(probs)[::-1][:3]
                top3 = [{"label": CLASS_NAMES[i], "prob": round(float(probs[i]), 4)} for i in top3_idx]

                if is_ood:
                    streak_count = 0
                    fuzzy_score, fuzzy_decision = 0.0, "REJECT"
                    box_color = (0, 0, 255)
                else:
                    streak_count = streak_count + 1 if pred_label == streak_label else 1
                    streak_label = pred_label
                    fuzzy_score, fuzzy_decision = evaluate_fuzzy_gate(conf, min(1.0, streak_count / 8.0))
                    box_color = (34, 197, 94) if fuzzy_decision == "AUTO_APPEND" else (255, 165, 0)

                if with_gradcam and not is_ood:
                    gcam_rgb, _ = compute_gradcam(MODEL, crop_pil, pred_idx, DEVICE)
                    frame[y1:y2, x1:x2] = cv2.cvtColor(cv2.resize(gcam_rgb, (x2 - x1, y2 - y1)), cv2.COLOR_RGB2BGR)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                SERVER_LIVE_STATE.update({
                    "pred_label": pred_label,
                    "confidence": round(conf, 4),
                    "top3": top3,
                    "is_ood": is_ood,
                    "mse": round(mse, 6),
                    "threshold": round(thresh, 6),
                    "fuzzy_score": round(fuzzy_score, 4),
                    "fuzzy_decision": fuzzy_decision,
                })

                _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
                time.sleep(0.03)
        finally:
            cap.release()
            SERVER_LIVE_STATE["running"] = False

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")
