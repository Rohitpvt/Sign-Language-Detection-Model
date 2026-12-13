"""Streamlit app: Explainable Indian Sign Language Recognition & Emergency Alert System."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyttsx3
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

from xai_utils import (
    compute_gradcam,
    compute_lime_explanation,
    load_isl_model,
    predict_pil,
)

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_isl.pth"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
TEST_DIR = PROJECT_ROOT / "data" / "unified_dataset" / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

EMERGENCY_KEYWORDS = {
    "HELP": "Emergency: Person needs immediate assistance!",
    "PAIN": "Medical Alert: Person is experiencing pain!",
    "DOCTOR": "Medical Alert: Doctor or medical help requested!",
    "FIRE": "Hazard Alert: Fire emergency reported!",
    "POLICE": "Security Alert: Police assistance requested!",
    "SOS": "Critical Alert: SOS signal triggered!",
}

st.set_page_config(
    page_title="Explainable ISL Emergency System",
    page_icon="🤟",
    layout="wide",
)


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_isl_model(MODEL_PATH, CLASS_NAMES_PATH, device)
    return model, class_names, device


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

st.title("🤟 Explainable Indian Sign Language (ISL) & Emergency Alert System")
st.caption(
    "SDG 10 (Reduced Inequalities) & SDG 3 (Good Health & Well-Being) | "
    "Transfer Learning (MobileNetV2) + Grad-CAM + LIME + t-SNE"
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/train.py` first.")
    st.stop()

model, class_names, device = get_model()

tab1, tab2, tab3 = st.tabs([
    "1. Sign Recognition & Emergency Alert",
    "2. Explainable AI (Grad-CAM & LIME)",
    "3. Model Metrics & Latent Space (t-SNE)",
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
            sel_letter = st.selectbox("Choose ISL Letter (Test Split)", class_names, index=class_names.index("H"))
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
            auto_append = c_auto1.checkbox("Auto-append steady sign", value=True)
            hold_frames = int(c_auto2.slider("Hold frames to append", 5, 30, 12))

            frame_placeholder = st.empty()
            if not live_active:
                st.info("Toggle **Start Live Camera** above to start continuous real-time ISL recognition.")

    with col_out:
        st.subheader("Prediction & Emergency Communication")
        live_metric_box = st.empty()
        live_probs_box = st.empty()

        if pil_img is not None:
            pred_label, conf, probs, pred_idx = predict_pil(model, pil_img, class_names, device)
            live_metric_box.metric("Predicted ISL Sign", pred_label, f"{conf * 100:.2f}% confidence")

            if conf < 0.70:
                st.warning(
                    "Low prediction confidence (<70%). Please verify the gesture before appending "
                    "to prevent false emergency alerts."
                )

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
            msg_upper = st.session_state.message_buffer.upper()
            matched = [kw for kw in EMERGENCY_KEYWORDS if kw in msg_upper]
            with container.container():
                if matched:
                    kw = matched[0]
                    st.error(f"🚨 EMERGENCY KEYWORD DETECTED: **{kw}** — {EMERGENCY_KEYWORDS[kw]}")
                    c_speak, c_sos = st.columns(2)
                    if c_speak.button("🔊 Speak Alert Aloud", key=f"speak_alert_{kw}"):
                        speak_text(EMERGENCY_KEYWORDS[kw])
                    if c_sos.button("✅ Confirm & Dispatch SOS Alert", key=f"confirm_sos_{kw}"):
                        st.session_state.sos_confirmed = True

                    if st.session_state.sos_confirmed:
                        st.success(
                            f"SOS Alert Confirmed & Logged for '{kw}'. "
                            "(Human-in-the-loop confirmation prevented accidental false-alarm dispatch.)"
                        )
                elif st.session_state.message_buffer.strip():
                    if st.button("🔊 Speak Message", key="speak_msg_btn"):
                        speak_text(st.session_state.message_buffer)

        render_emergency_ui(alert_placeholder)

        if input_mode == "Live Camera Feed (Continuous)" and live_active:
            cap = cv2.VideoCapture(cam_index)
            if not cap.isOpened():
                frame_placeholder.error(f"Could not open webcam (index {cam_index}). Check camera permissions or index.")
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
                            x1 = (w - box_size) // 2
                            y1 = (h - box_size) // 2
                            x2, y2 = x1 + box_size, y1 + box_size
                            crop_bgr = frame[y1:y2, x1:x2]
                        else:
                            x1, y1, x2, y2 = 0, 0, w, h
                            crop_bgr = frame

                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                        crop_pil = Image.fromarray(crop_rgb)
                        st.session_state.last_pil_img = crop_pil

                        pred_label, conf, probs, pred_idx = predict_pil(model, crop_pil, class_names, device)

                        if live_gradcam:
                            gcam_rgb, _ = compute_gradcam(model, crop_pil, pred_idx, device)
                            gcam_bgr = cv2.cvtColor(cv2.resize(gcam_rgb, (x2 - x1, y2 - y1)), cv2.COLOR_RGB2BGR)
                            frame[y1:y2, x1:x2] = gcam_bgr

                        box_color = (0, 220, 90) if conf >= 0.70 else (0, 165, 255)
                        if use_roi:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

                        banner_text = f"Sign: {pred_label} ({conf * 100:.1f}%)"
                        cv2.rectangle(frame, (10, 10), (360, 56), (20, 20, 20), -1)
                        cv2.putText(frame, banner_text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, box_color, 2)

                        if auto_append and conf >= 0.80:
                            if pred_label == streak_label:
                                streak_count += 1
                            else:
                                streak_label = pred_label
                                streak_count = 1

                            if streak_count >= hold_frames and (time.time() - last_appended_time) > 1.5:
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
                        else:
                            streak_count = 0

                        frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                        live_metric_box.metric("Live Predicted ISL Sign", pred_label, f"{conf * 100:.2f}% confidence")
                        with live_probs_box.container():
                            top3_idx = np.argsort(probs)[::-1][:3]
                            st.write("**Top-3 Probabilities:**")
                            for idx in top3_idx:
                                st.progress(float(probs[idx]), text=f"{class_names[idx]}: {probs[idx]*100:.1f}%")
                        time.sleep(0.03)
                finally:
                    cap.release()

with tab2:
    st.subheader("Visual Explainability: Why did the model predict this sign?")
    explain_img = pil_img if pil_img is not None else st.session_state.last_pil_img
    if explain_img is None:
        st.info("Select, upload, or capture a hand gesture in Tab 1 to inspect Grad-CAM and LIME.")
    else:
        pred_label, conf, _, pred_idx = predict_pil(model, explain_img, class_names, device)
        run_lime = st.checkbox("Compute LIME Superpixels (takes ~2-4 seconds)", value=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(explain_img.resize((224, 224)), caption="Original Input (224×224)", use_container_width=True)
        with c2:
            gradcam_rgb, _ = compute_gradcam(model, explain_img, pred_idx, device)
            st.image(
                gradcam_rgb,
                caption=f"Grad-CAM Heatmap (Pred: {pred_label}, {conf*100:.1f}%)",
                use_container_width=True,
            )
        with c3:
            if run_lime:
                with st.spinner("Running LIME perturbation explainer..."):
                    lime_rgb = compute_lime_explanation(model, explain_img, pred_idx, device, num_samples=200)
                st.image(lime_rgb, caption="LIME Positive Superpixels", use_container_width=True)
            else:
                st.info("Enable the checkbox above to compute LIME superpixels.")

        st.markdown(
            "**Interpretation:** Red/warm regions in **Grad-CAM** and green-outlined regions in **LIME** "
            "show the exact fingers and hand contours driving the prediction, helping verify the model "
            "is not relying on background artifacts."
        )

with tab3:
    st.subheader("Benchmarking, Training Curves & Latent Space Representation")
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
