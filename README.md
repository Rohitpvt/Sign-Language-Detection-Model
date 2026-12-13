# Explainable Indian Sign Language (ISL) Recognition & Emergency Alert System

An **Explainable AI (XAI)** deep learning application that recognizes **Indian Sign Language (A–Z)** hand gestures, translates them into text and speech, and triggers a **confirmation-gated Emergency Alert** when critical keywords (`HELP`, `DOCTOR`, `PAIN`, `FIRE`, `POLICE`, `SOS`) are detected.

Aligned with **UN SDG 10 (Reduced Inequalities)** and **UN SDG 3 (Good Health and Well-Being)**.

---

## Key Features
- **Transfer Learning (Unit 4):** Two-stage fine-tuning of pre-trained `MobileNetV2` (`IMAGENET1K_V2`) on 15,600 ISL A–Z images (80/10/10 split).
- **Representation Learning (Unit 2):** Data augmentation, label smoothing, dropout regularization, and **t-SNE** visualization of 1280-D latent embeddings.
- **Explainable AI (Unit 3):**
  - **Grad-CAM** heatmaps highlighting hand/finger regions driving each prediction.
  - **LIME** superpixel explanations for local interpretability.
  - **Human-in-the-loop SOS confirmation** and confidence thresholding (<70% warning) to mitigate the consequences of false predictions in emergencies.
- **Interactive Streamlit App:** Upload images, test on held-out samples, or use webcam input, with Text-to-Speech (`pyttsx3`) output.

## Results Summary
| Architecture | Test Accuracy | Macro F1 | Params | Webcam Speed |
| --- | --- | --- | --- | --- |
| **MobileNetV2** (Primary) | **99.38%** | **0.9938** | **2.26M** | **74.5 FPS** |
| **EfficientNet-B0** | **99.50%** | **0.9950** | 4.04M | 55.1 FPS |
| **ResNet50** | **99.57%** | **0.9957** | 23.56M | 48.2 FPS |

- **Convolutional Autoencoder OOD Guard:** Valid hand gestures `p99 MSE = 0.0086`, OOD threshold = `0.0130`, random noise = `0.0927`.
- **XAI Faithfulness (Top-20% Grad-CAM Deletion Drop):** `H: 85.35%`, `E: 49.55%`, `L: 62.16%`, `P: 87.70%`.
- **1-Handed ASL Evaluation (`Vishesta`, 208 images):** `93.75%` Top-1, `99.52%` Top-3.

## Quickstart
```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) Re-run dataset preparation, training, and XAI snapshot generation
python src/prepare_dataset.py
python src/train.py
python src/generate_xai_snapshots.py

# 3. Launch the Meridyn Precision Web UI (Recommended)
uvicorn server:app --host 127.0.0.1 --port 8000

# Or launch the Streamlit UI
streamlit run app.py
```

## Project Structure
```text
├── app.py                         # Streamlit web UI + Emergency Alert system
├── requirements.txt
├── src/
│   ├── prepare_dataset.py         # Deterministic 80/10/10 train/val/test splitter
│   ├── train.py                   # MobileNetV2 two-stage transfer learning + metrics
│   ├── xai_utils.py               # Grad-CAM, LIME, and t-SNE utilities
│   └── generate_xai_snapshots.py  # Generates report-ready XAI visual grids
├── models/                        # Saved MobileNetV2 checkpoint & class_names.json
├── outputs/                       # Training curves, confusion matrix, t-SNE, XAI snapshots
└── docs/
    └── PROJECT_REPORT.md          # Full academic documentation
```

## Visual Results & XAI Snapshots
### Training & Validation Curves
![Training History](outputs/training_history.png)

### Explainable AI (Grad-CAM & LIME for "H-E-L-P")
![XAI Snapshots](outputs/xai_help_snapshots.png)

### Latent Space Representation (t-SNE)
![t-SNE Latent Space](outputs/tsne_latent_space.png)

## Documentation & License
- Full academic report: [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
- Licensed under the [MIT License](LICENSE).
