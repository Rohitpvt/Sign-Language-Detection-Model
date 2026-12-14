"""Streamlit app: Explainable Sign Language (ISL+ASL) Recognition & Emergency Alert System."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyttsx3
import streamlit as st
import torch
from PIL import Image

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

st.set_page_config(
    page_title="SIGN // MERIDYN — Explainable Sign Language System",
    page_icon="🤟",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Doto:wght@600;700&family=Space+Grotesk:wght@400;500;700&family=Space+Mono:wght@400;700&display=swap');
    html, body, [class*="css"] {
        background-color: #040404 !important;
        color: #E8EDF2 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    .stApp { background-color: #040404; background-image: linear-gradient(rgba(232,237,242,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(232,237,242,0.03) 1px, transparent 1px); background-size: 3rem 3rem; }
    [data-testid="stSidebar"] { background-color: #080808 !important; border-right: 1px solid rgba(232,237,242,0.08); }
    [data-testid="stMetric"] { background-color: #080808; border: 1px solid rgba(232,237,242,0.1); padding: 1rem; border-radius: 2px; }
    [data-testid="stMetricValue"] { font-family: 'Doto', monospace !important; color: #E8EDF2 !important; }
    .stButton > button { border-radius: 2px !important; font-family: 'Space Mono', monospace !important; text-transform: uppercase; letter-spacing: 0.12em; border: 1px solid rgba(232,237,242,0.2); background-color: #080808; color: #E8EDF2; }
    .stButton > button:hover { border-color: #E8EDF2; background-color: #E8EDF2; color: #040404; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)
    ae, ae_cfg = (None, None)
    if AE_PATH.exists() and AE_CFG_PATH.exists():
        ae, ae_cfg = load_autoencoder_ood(AE_PATH, AE_CFG_PATH, device)
    return model, class_names, ae, ae_cfg, device


def speak_text(text: str) -> None:
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 155)
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        st.warning(f"Text-to-Speech unavailable on this audio device: {exc}")


if "message_buffer" not in st.session_state:
    st.session_state.message_buffer = ""
if "sos_confirmed" not in st.session_state:
    st.session_state.sos_confirmed = False
if "last_pil_img" not in st.session_state:
    st.session_state.last_pil_img = None

with st.sidebar:
    st.header("System Controls")
    enable_ood = st.checkbox("Autoencoder OOD 'No-Sign' Guard", value=True)
    llm_api_key = st.text_input("Optional Google AI Studio (Gemini) Key (Unit 4 LLM)", type="password")
    st.caption("Leave API key blank to use the built-in bilingual offline emergency contextualizer.")

st.title("🤟 Explainable Sign Language (ISL + ASL) & Emergency Alert System")
st.caption(
    "SDG 10 & SDG 3 | MobileNetV2 + Autoencoder OOD + Fuzzy Inference + "
    "Grad-CAM / LIME / SHAP + Sequence Attention"
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/train.py` first.")
    st.stop()

model, class_names, ae_model, ae_cfg, device = get_models()

tab1, tab2, tab3 = st.tabs([
    "1. Sign Recognition & Emergency Alert",
    "2. Explainable AI (Grad-CAM, LIME & SHAP)",
    "3. Benchmarks, Metrics & Latent Space",
])

with tab1:
    col_in, col_out = st.columns([1, 1.2])

    with col_in:
        st.subheader("Input Hand Gesture")
        input_mode = st.radio(
            "Select Input Source",
            [
                "Live Camera Feed (Continuous)",
                "Sample from Test Set",
                "Upload Gesture Image",
                "Webcam Snapshot",
            ],
            horizontal=True,
        )

        pil_img = None
        if input_mode == "Sample from Test Set":
            sel_letter = st.selectbox("Choose Sign Letter (Test Split)", class_names, index=class_names.index("H"))
            sample_files = sorted((TEST_DIR / sel_letter).iterdir())
            sample_idx = st.slider("Sample Image Index", 0, max(0, len(sample_files) - 1), 0)
            pil_img = Image.open(sample_files[sample_idx]).convert("RGB")
        elif input_mode == "Upload Gesture Image":
            uploaded = st.file_uploader("Upload JPG/PNG hand gesture", type=["jpg", "jpeg", "png"])
            if uploaded:
                pil_img = Image.open(uploaded).convert("RGB")
        elif input_mode == "Webcam Snapshot":
            cam_img = st.camera_input("Capture hand gesture")
            if cam_img:
                pil_img = Image.open(cam_img).convert("RGB")

        if pil_img is not None:
            st.session_state.last_pil_img = pil_img
            st.image(pil_img, caption="Input Gesture", width=300)

        live_active = False
        if input_mode == "Live Camera Feed (Continuous)":
            c_cam1, c_cam2 = st.columns(2)
            live_active = c_cam1.toggle("Start Live Camera", value=False)
            cam_index = int(c_cam2.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1))

            c_opt1, c_opt2 = st.columns(2)
            use_roi = c_opt1.checkbox("Use Center Hand ROI Box", value=True)
            live_gradcam = c_opt2.checkbox("Live Grad-CAM Overlay", value=False)

            c_auto1, c_auto2 = st.columns(2)
            auto_append = c_auto1.checkbox("Fuzzy Auto-Append Steady Sign", value=True)
            hold_frames = int(c_auto2.slider("Target hold frames", 5, 30, 12))

            frame_placeholder = st.empty()
            if not live_active:
                st.info("Toggle **Start Live Camera** above for continuous real-time recognition.")

    with col_out:
        st.subheader("Prediction & Emergency Communication")
        live_metric_box = st.empty()
        live_probs_box = st.empty()
        ood_box = st.empty()

        if pil_img is not None:
            is_ood, mse, thresh = (False, 0.0, 0.0)
            if enable_ood and ae_model is not None:
                is_ood, mse, thresh = check_ood_gesture(ae_model, ae_cfg, pil_img, device)

            pred_label, conf, probs, pred_idx = predict_pil(model, pil_img, class_names, device)
            live_metric_box.metric("Predicted Sign", pred_label, f"{conf * 100:.2f}% confidence")

            if is_ood:
                ood_box.warning(
                    f"Autoencoder OOD Guard: High reconstruction error (MSE={mse:.4f} > {thresh:.4f}). "
                    "Frame may not contain a valid hand sign."
                )
            elif conf < 0.70:
                ood_box.warning("Low confidence (<70%). Verify gesture before appending.")

            with live_probs_box.container():
                top3_idx = np.argsort(probs)[::-1][:3]
                st.write("**Top-3 Probabilities:**")
                for idx in top3_idx:
                    st.progress(float(probs[idx]), text=f"{class_names[idx]}: {probs[idx]*100:.1f}%")

            b1, b2, b3, b4 = st.columns(4)
            if b1.button(f"➕ Add '{pred_label}'"):
                st.session_state.message_buffer += pred_label
                st.session_state.sos_confirmed = False
            if b2.button("⎵ Space"):
                st.session_state.message_buffer += " "
            if b3.button("⌫ Backspace"):
                st.session_state.message_buffer = st.session_state.message_buffer[:-1]
                st.session_state.sos_confirmed = False
            if b4.button("🗑️ Clear"):
                st.session_state.message_buffer = ""
                st.session_state.sos_confirmed = False

        st.divider()
        msg_placeholder = st.empty()
        msg_placeholder.text_input("Recognized Message Buffer", value=st.session_state.message_buffer, disabled=True)

        q1, q2, q3 = st.columns(3)
        if q1.button("Demo: HELP"):
            st.session_state.message_buffer = "HELP"
            st.session_state.sos_confirmed = False
            st.rerun()
        if q2.button("Demo: DOCTOR"):
            st.session_state.message_buffer = "DOCTOR"
            st.session_state.sos_confirmed = False
            st.rerun()
        if q3.button("Demo: FIRE"):
            st.session_state.message_buffer = "FIRE"
            st.session_state.sos_confirmed = False
            st.rerun()

        alert_placeholder = st.empty()

        def render_emergency_ui(container):
            ctx = contextualize_emergency_message(st.session_state.message_buffer, api_key=llm_api_key or None)
            attn = compute_sequence_attention(st.session_state.message_buffer)
            with container.container():
                if ctx["is_emergency"]:
                    kw = ctx["keyword"]
                    st.error(f"🚨 {ctx['severity']} ALERT — Keyword: **{kw}**")
                    st.write(f"**EN:** {ctx['english']}")
                    st.write(f"**HI:** {ctx['hindi']}")
                    if attn:
                        attn_str = " ".join(f"`{ch}({w:.2f})`" for ch, w in attn)
                        st.caption(f"Sequence Attention Weights: {attn_str}")

                    c_speak, c_sos = st.columns(2)
                    if c_speak.button("🔊 Speak Alert Aloud", key=f"speak_alert_{kw}"):
                        speak_text(ctx["english"])
                    if c_sos.button("✅ Confirm & Dispatch SOS Alert", key=f"confirm_sos_{kw}"):
                        st.session_state.sos_confirmed = True

                    if st.session_state.sos_confirmed:
                        st.success(
                            f"SOS Alert Confirmed & Logged for '{kw}' (source: {ctx['source']}). "
                            "Human-in-the-loop confirmation prevented false-alarm dispatch."
                        )
                elif st.session_state.message_buffer.strip():
                    if st.button("🔊 Speak Message", key="speak_msg_btn"):
                        speak_text(st.session_state.message_buffer)

        render_emergency_ui(alert_placeholder)

        if input_mode == "Live Camera Feed (Continuous)" and live_active:
            cap = cv2.VideoCapture(cam_index)
            if not cap.isOpened():
                frame_placeholder.error(f"Could not open webcam (index {cam_index}). Check camera permissions.")
            else:
                streak_label = None
                streak_count = 0
                last_appended_time = 0.0
                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            frame_placeholder.warning("Failed to read frame from webcam.")
                            break

                        frame = cv2.flip(frame, 1)
                        h, w, _ = frame.shape
                        if use_roi:
                            box_size = int(min(h, w) * 0.6)
                            x1, y1 = (w - box_size) // 2, (h - box_size) // 2
                            x2, y2 = x1 + box_size, y1 + box_size
                            crop_bgr = frame[y1:y2, x1:x2]
                        else:
                            x1, y1, x2, y2 = 0, 0, w, h
                            crop_bgr = frame

                        crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                        st.session_state.last_pil_img = crop_pil

                        is_ood, mse, thresh = (False, 0.0, 0.0)
                        if enable_ood and ae_model is not None:
                            is_ood, mse, thresh = check_ood_gesture(ae_model, ae_cfg, crop_pil, device)

                        pred_label, conf, probs, pred_idx = predict_pil(model, crop_pil, class_names, device)

                        if live_gradcam and not is_ood:
                            gcam_rgb, _ = compute_gradcam(model, crop_pil, pred_idx, device)
                            frame[y1:y2, x1:x2] = cv2.cvtColor(cv2.resize(gcam_rgb, (x2 - x1, y2 - y1)), cv2.COLOR_RGB2BGR)

                        if is_ood:
                            box_color = (0, 0, 255)
                            banner_text = f"No Sign (OOD MSE={mse:.3f})"
                            streak_count = 0
                            fuzzy_decision = "REJECT"
                            fuzzy_score = 0.0
                        else:
                            if pred_label == streak_label:
                                streak_count += 1
                            else:
                                streak_label = pred_label
                                streak_count = 1
                            fuzzy_score, fuzzy_decision = evaluate_fuzzy_gate(conf, streak_count / max(1, hold_frames))
                            box_color = (0, 220, 90) if fuzzy_decision == "AUTO_APPEND" else (0, 165, 255)
                            banner_text = f"{pred_label} ({conf*100:.0f}%) | FIS:{fuzzy_score:.2f}"

                        if use_roi:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
                        cv2.rectangle(frame, (10, 10), (430, 56), (20, 20, 20), -1)
                        cv2.putText(frame, banner_text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2)

                        if auto_append and not is_ood and fuzzy_decision == "AUTO_APPEND" and (time.time() - last_appended_time) > 1.5:
                            st.session_state.message_buffer += pred_label
                            st.session_state.sos_confirmed = False
                            last_appended_time = time.time()
                            streak_count = 0
                            msg_placeholder.text_input(
                                "Recognized Message Buffer",
                                value=st.session_state.message_buffer,
                                disabled=True,
                                key=f"buf_{last_appended_time}",
                            )
                            render_emergency_ui(alert_placeholder)

                        frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                        live_metric_box.metric("Live Predicted Sign", "OOD" if is_ood else pred_label, f"{conf * 100:.2f}% | FIS {fuzzy_score:.2f}")
                        with live_probs_box.container():
                            top3_idx = np.argsort(probs)[::-1][:3]
                            st.write("**Top-3 Probabilities:**")
                            for idx in top3_idx:
                                st.progress(float(probs[idx]), text=f"{class_names[idx]}: {probs[idx]*100:.1f}%")
                        time.sleep(0.03)
                finally:
                    cap.release()

with tab2:
    st.subheader("Visual Explainability & Faithfulness Evaluation (Unit 3)")
    explain_img = pil_img if pil_img is not None else st.session_state.last_pil_img
    if explain_img is None:
        st.info("Select, upload, or capture a hand gesture in Tab 1 to inspect Grad-CAM, LIME, and SHAP.")
    else:
        pred_label, conf, _, pred_idx = predict_pil(model, explain_img, class_names, device)
        c_opt_a, c_opt_b = st.columns(2)
        run_lime = c_opt_a.checkbox("Compute LIME Superpixels (~2-3s)", value=True)
        run_shap = c_opt_b.checkbox("Compute SHAP Partition Attribution (~2-4s)", value=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(explain_img.resize((224, 224)), caption="Original Input", use_container_width=True)
        with c2:
            gradcam_rgb, cam_map = compute_gradcam(model, explain_img, pred_idx, device)
            faith = evaluate_xai_faithfulness(model, explain_img, pred_idx, cam_map, device)
            st.image(gradcam_rgb, caption=f"Grad-CAM ({pred_label}: {conf*100:.1f}%)", use_container_width=True)
        with c3:
            if run_lime:
                with st.spinner("Running LIME..."):
                    lime_rgb = compute_lime_explanation(model, explain_img, pred_idx, device, num_samples=200)
                st.image(lime_rgb, caption="LIME Superpixels", use_container_width=True)
            else:
                st.info("Enable LIME above.")
        with c4:
            if run_shap:
                with st.spinner("Running SHAP..."):
                    shap_rgb = compute_shap_explanation(model, explain_img, pred_idx, device, max_evals=100)
                st.image(shap_rgb, caption="SHAP Attribution", use_container_width=True)
            else:
                st.info("Enable SHAP above.")

        st.metric(
            "Grad-CAM Faithfulness (Top-20% Deletion Confidence Drop)",
            f"{faith['faithfulness_drop']*100:.2f}%",
            f"Orig: {faith['conf_original']*100:.1f}% → Masked: {faith['conf_after_deletion']*100:.1f}%",
        )

with tab3:
    st.subheader("Foundational Model Benchmarking, Metrics & Latent Space")
    bench_path = OUTPUT_DIR / "benchmark_results.json"
    if bench_path.exists():
        bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        st.write("**Unit 4: Pre-Trained CNN Benchmark (Unified ISL + ASL Test Set)**")
        st.dataframe(pd.DataFrame(bench_data), use_container_width=True)
        if (OUTPUT_DIR / "model_benchmark.png").exists():
            st.image(str(OUTPUT_DIR / "model_benchmark.png"), caption="Model Accuracy vs. Webcam FPS", use_container_width=True)

    metrics_path = OUTPUT_DIR / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{m['test_accuracy']*100:.2f}%")
        m2.metric("Best Val Accuracy", f"{m['best_val_accuracy']*100:.2f}%")
        m3.metric("Macro F1-Score", f"{m['macro_f1']:.4f}")
        m4.metric("Training Time", f"{m['training_seconds']}s")

    c_hist, c_tsne = st.columns(2)
    if (OUTPUT_DIR / "training_history.png").exists():
        c_hist.image(str(OUTPUT_DIR / "training_history.png"), caption="Training & Validation Curves", use_container_width=True)
    if (OUTPUT_DIR / "tsne_latent_space.png").exists():
        c_tsne.image(str(OUTPUT_DIR / "tsne_latent_space.png"), caption="t-SNE of 1280-D Latent Space", use_container_width=True)

    if (OUTPUT_DIR / "confusion_matrix.png").exists():
        st.image(str(OUTPUT_DIR / "confusion_matrix.png"), caption="Test Set Confusion Matrix (A-Z)", use_container_width=True)
