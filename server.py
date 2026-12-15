"""FastAPI backend serving the Meridyn Precision Sign Language, MediaPipe Hybrid & XAI web UI."""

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
from hybrid_predictor import (
    load_calibration_bank,
    load_landmark_mlp,
    predict_hybrid,
    save_calibration_bank,
)
from landmark_utils import create_hand_landmarker, extract_hand_features
from sequence_emergency import (
    compute_sequence_attention,
    contextualize_emergency_message,
    get_emergency_suggestions,
)
from xai_utils import (
    check_ood_gesture,
    compute_fast_cam,
    compute_gradcam,
    compute_lime_explanation,
    compute_shap_explanation,
    evaluate_xai_faithfulness,
    load_autoencoder_ood,
    load_isl_model,
)

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
LANDMARK_MLP_PATH = PROJECT_ROOT / "models" / "landmark_mlp.pth"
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
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
MODEL, CLASS_NAMES = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, DEVICE)
AE_MODEL, AE_CFG = (None, None)
if AE_PATH.exists() and AE_CFG_PATH.exists():
    AE_MODEL, AE_CFG = load_autoencoder_ood(AE_PATH, AE_CFG_PATH, DEVICE)

LANDMARKER = create_hand_landmarker(num_hands=2, min_confidence=0.30)
LANDMARK_MLP = load_landmark_mlp(LANDMARK_MLP_PATH, len(CLASS_NAMES), DEVICE)
CALIBRATION_BANK = load_calibration_bank()

# Warm up CUDA/cuDNN forward and Grad-CAM backward kernels once at startup
try:
    _warm_pil = Image.new("RGB", (224, 224), (128, 128, 128))
    _ = predict_hybrid(_warm_pil, MODEL, CLASS_NAMES, DEVICE, landmarker=None, landmark_mlp=LANDMARK_MLP)
    _ = compute_gradcam(MODEL, _warm_pil, 0, DEVICE)
except Exception:
    pass

SERVER_LIVE_STATE = {
    "running": False,
    "pred_label": "--",
    "confidence": 0.0,
    "top3": [],
    "is_ood": False,
    "no_hand": False,
    "num_hands": 0,
    "mse": 0.0,
    "threshold": 0.0,
    "fuzzy_score": 0.0,
    "fuzzy_decision": "REJECT",
    "error": None,
}
_LAST_ROI_PIL = None


def _np_to_b64(rgb_arr: np.ndarray, use_jpeg: bool = True) -> str:
    if use_jpeg:
        bgr = cv2.cvtColor(rgb_arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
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


@app.get("/.well-known/appspecific/com.chrome.devtools.json")
def chrome_devtools_probe():
    return Response(status_code=204)


@app.get("/api/overview")
def get_overview():
    def _read_json(path: Path, default):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    global LANDMARK_MLP
    if LANDMARK_MLP is None and LANDMARK_MLP_PATH.exists():
        LANDMARK_MLP = load_landmark_mlp(LANDMARK_MLP_PATH, len(CLASS_NAMES), DEVICE)

    return {
        "device": str(DEVICE),
        "classes": CLASS_NAMES,
        "metrics": _read_json(OUTPUT_DIR / "metrics.json", {}),
        "benchmark": _read_json(OUTPUT_DIR / "benchmark_results.json", []),
        "landmark_metrics": _read_json(OUTPUT_DIR / "landmark_metrics.json", {}),
        "ae_config": AE_CFG or {},
        "faithfulness": _read_json(OUTPUT_DIR / "xai_faithfulness.json", {}),
        "calibrated_counts": {k: len(v) for k, v in CALIBRATION_BANK.items()},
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


def _get_landmark_mlp():
    global LANDMARK_MLP
    if LANDMARK_MLP is None and LANDMARK_MLP_PATH.exists():
        LANDMARK_MLP = load_landmark_mlp(LANDMARK_MLP_PATH, len(CLASS_NAMES), DEVICE)
    return LANDMARK_MLP


def _format_top3(probs: np.ndarray) -> list[dict]:
    top3_idx = np.argsort(probs)[::-1][:3]
    return [{"label": CLASS_NAMES[i], "prob": round(float(probs[i]), 4)} for i in top3_idx]


def _composite_gradcam_on_frame(
    base_rgb: np.ndarray,
    gradcam_rgb: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    alpha: float = 1.0,
) -> np.ndarray:
    """Place cropped Grad-CAM heatmap back into its original frame bbox so live view never zooms."""
    out = base_rgb.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = bbox if bbox is not None else (0, 0, w, h)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return out
    patch = cv2.resize(gradcam_rgb, (x2 - x1, y2 - y1))
    if alpha >= 1.0:
        out[y1:y2, x1:x2] = patch
    else:
        out[y1:y2, x1:x2] = cv2.addWeighted(out[y1:y2, x1:x2], 1.0 - alpha, patch, alpha, 0)
    return out


@app.post("/api/predict")
async def api_predict(
    file: UploadFile | None = File(default=None),
    sample_letter: str | None = Form(default=None),
    sample_name: str | None = Form(default=None),
    streak_ratio: float = Form(default=1.0),
    enable_ood: bool = Form(default=True),
    with_gradcam: bool = Form(default=False),
    with_skeleton: bool = Form(default=False),
    require_hands: bool = Form(default=False),
):
    landmark_mlp = _get_landmark_mlp()

    raw = await file.read() if file is not None else None
    pil_img = _pil_from_request(raw, sample_letter, sample_name)

    res = predict_hybrid(
        pil_img,
        MODEL,
        CLASS_NAMES,
        DEVICE,
        landmarker=LANDMARKER,
        landmark_mlp=landmark_mlp,
        calibration_bank=CALIBRATION_BANK,
        require_hands=require_hands,
        draw_skeleton=with_skeleton,
    )

    if res["no_hand"]:
        resp = {
            "pred_label": "--",
            "confidence": 0.0,
            "top3": [],
            "is_ood": True,
            "no_hand": True,
            "num_hands": 0,
            "mse": 0.0,
            "threshold": 0.0,
            "fuzzy_score": 0.0,
            "fuzzy_decision": "REJECT",
        }
        if with_skeleton and res["skeleton_rgb"] is not None:
            resp["skeleton_b64"] = _np_to_b64(res["skeleton_rgb"])
        return resp

    is_ood, mse, thresh = (False, 0.0, 0.0)
    if enable_ood and AE_MODEL is not None and res["num_hands"] == 0:
        is_ood, mse, thresh = check_ood_gesture(AE_MODEL, AE_CFG, res["crop_pil"], DEVICE)

    top3 = _format_top3(res["probs"])
    fuzzy_score, fuzzy_decision = evaluate_fuzzy_gate(res["confidence"], streak_ratio)

    resp = {
        "pred_label": res["pred_label"],
        "confidence": round(res["confidence"], 4),
        "top3": top3,
        "is_ood": is_ood,
        "no_hand": False,
        "num_hands": res["num_hands"],
        "mse": round(mse, 6),
        "threshold": round(thresh, 6),
        "fuzzy_score": round(fuzzy_score, 4),
        "fuzzy_decision": fuzzy_decision,
    }
    if with_gradcam and not is_ood:
        gradcam_rgb = compute_fast_cam(MODEL, res["crop_pil"], res["pred_idx"], DEVICE)
        full_rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        resp["gradcam_b64"] = _np_to_b64(_composite_gradcam_on_frame(full_rgb, gradcam_rgb, res.get("bbox")))
    if with_skeleton and res["skeleton_rgb"] is not None:
        resp["skeleton_b64"] = _np_to_b64(res["skeleton_rgb"])
    return resp


@app.post("/api/calibrate")
async def api_calibrate(
    label: str = Form(...),
    file: UploadFile | None = File(default=None),
    sample_letter: str | None = Form(default=None),
    sample_name: str | None = Form(default=None),
):
    """Add a few-shot 136-D MediaPipe landmark sample for personalized user calibration."""
    lbl = label.strip().upper()
    if lbl not in CLASS_NAMES:
        return JSONResponse({"ok": False, "error": f"Invalid label: {lbl}"}, status_code=400)

    raw = await file.read() if file is not None else None
    pil_img = _pil_from_request(raw, sample_letter, sample_name)
    num_hands, vec, _, _ = extract_hand_features(LANDMARKER, pil_img)
    if num_hands == 0:
        return {"ok": False, "error": "No hand detected in frame for calibration."}

    CALIBRATION_BANK.setdefault(lbl, []).append(vec.tolist())
    save_calibration_bank(CALIBRATION_BANK)
    return {"ok": True, "label": lbl, "count": len(CALIBRATION_BANK[lbl])}


@app.post("/api/calibrate/clear")
def api_calibrate_clear():
    CALIBRATION_BANK.clear()
    save_calibration_bank(CALIBRATION_BANK)
    return {"ok": True}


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
    res = predict_hybrid(pil_img, MODEL, CLASS_NAMES, DEVICE, landmarker=LANDMARKER, landmark_mlp=_get_landmark_mlp())
    crop_img = res["crop_pil"]
    pred_label, conf, pred_idx = res["pred_label"], res["confidence"], res["pred_idx"]

    orig_b64 = _np_to_b64(np.array(crop_img.resize((224, 224)), dtype=np.uint8))
    gradcam_rgb, cam_map = compute_gradcam(MODEL, crop_img, pred_idx, DEVICE)
    faith = evaluate_xai_faithfulness(MODEL, crop_img, pred_idx, cam_map, DEVICE)

    result = {
        "pred_label": pred_label,
        "confidence": round(conf, 4),
        "orig_b64": orig_b64,
        "gradcam_b64": _np_to_b64(gradcam_rgb),
        "faithfulness": faith,
    }
    if run_lime:
        lime_rgb = compute_lime_explanation(MODEL, crop_img, pred_idx, DEVICE, num_samples=160)
        result["lime_b64"] = _np_to_b64(lime_rgb)
    if run_shap:
        shap_rgb = compute_shap_explanation(MODEL, crop_img, pred_idx, DEVICE, max_evals=80)
        result["shap_b64"] = _np_to_b64(shap_rgb)
    return JSONResponse(result)


@app.post("/api/emergency")
async def api_emergency(
    message: str = Form(default=""),
    api_key: str | None = Form(default=None),
):
    ctx = contextualize_emergency_message(message, api_key=api_key or None)
    attn = compute_sequence_attention(message)
    suggestions = get_emergency_suggestions(message)
    return {
        "context": ctx,
        "attention": [{"char": ch, "weight": w} for ch, w in attn],
        "suggestions": suggestions,
    }


@app.get("/api/text_to_isl")
def api_text_to_isl(text: str = ""):
    """Bidirectional Responder Mode: map English text to visual ISL sign cards."""
    cards = []
    for ch in text.upper():
        if ch == " ":
            cards.append({"char": "SPACE", "url": None})
        elif ch in CLASS_NAMES:
            cls_dir = TEST_DIR / ch
            isl_files = sorted([p.name for p in cls_dir.iterdir() if p.name.startswith("isl_")]) if cls_dir.exists() else []
            if not isl_files and cls_dir.exists():
                isl_files = sorted([p.name for p in cls_dir.iterdir() if p.is_file()])
            url = f"/samples/{ch}/{isl_files[0]}" if isl_files else None
            cards.append({"char": ch, "url": url})
    return {"text": text.upper(), "cards": cards}


@app.get("/api/live_state")
def get_live_state():
    return SERVER_LIVE_STATE


@app.post("/api/video_stop")
def stop_video_feed():
    SERVER_LIVE_STATE["running"] = False
    return {"stopped": True}


@app.get("/api/video_feed")
def video_feed(cam_index: int = 0, enable_ood: bool = True, with_gradcam: bool = False):
    """Server-side OpenCV MJPEG stream with 21-keypoint MediaPipe skeleton & hybrid inference."""
    SERVER_LIVE_STATE["running"] = True
    SERVER_LIVE_STATE["error"] = None

    def generate():
        global _LAST_ROI_PIL
        landmark_mlp = _get_landmark_mlp()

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
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(rgb_frame)

                res = predict_hybrid(
                    pil_frame,
                    MODEL,
                    CLASS_NAMES,
                    DEVICE,
                    landmarker=LANDMARKER,
                    landmark_mlp=landmark_mlp,
                    calibration_bank=CALIBRATION_BANK,
                    require_hands=True,
                    draw_skeleton=True,
                )
                _LAST_ROI_PIL = res["crop_pil"]

                if res["no_hand"]:
                    streak_count = 0
                    fuzzy_score, fuzzy_decision = 0.0, "REJECT"
                    vis_rgb = res["skeleton_rgb"]
                    SERVER_LIVE_STATE.update({
                        "pred_label": "--",
                        "confidence": 0.0,
                        "top3": [],
                        "is_ood": True,
                        "no_hand": True,
                        "num_hands": 0,
                        "fuzzy_score": 0.0,
                        "fuzzy_decision": "REJECT",
                    })
                else:
                    pred_label, conf, probs, pred_idx = res["pred_label"], res["confidence"], res["probs"], res["pred_idx"]
                    top3 = _format_top3(probs)
                    streak_count = streak_count + 1 if pred_label == streak_label else 1
                    streak_label = pred_label
                    fuzzy_score, fuzzy_decision = evaluate_fuzzy_gate(conf, min(1.0, streak_count / 8.0))
                    vis_rgb = res["skeleton_rgb"]
                    if with_gradcam:
                        gcam_rgb = compute_fast_cam(MODEL, res["crop_pil"], pred_idx, DEVICE)
                        vis_rgb = _composite_gradcam_on_frame(vis_rgb, gcam_rgb, res.get("bbox"), alpha=0.45)

                    SERVER_LIVE_STATE.update({
                        "pred_label": pred_label,
                        "confidence": round(conf, 4),
                        "top3": top3,
                        "is_ood": False,
                        "no_hand": False,
                        "num_hands": res["num_hands"],
                        "fuzzy_score": round(fuzzy_score, 4),
                        "fuzzy_decision": fuzzy_decision,
                    })

                vis_bgr = cv2.cvtColor(cv2.flip(vis_rgb, 1), cv2.COLOR_RGB2BGR)
                _, jpg = cv2.imencode(".jpg", vis_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
                time.sleep(0.03)
        finally:
            cap.release()
            SERVER_LIVE_STATE["running"] = False

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")
