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
| Metric | Value |
| --- | --- |
| Test Accuracy | **100.00%** (1,560 test images) |
| Validation Accuracy | **100.00%** (1,560 val images) |
| Macro F1-Score | **1.0000** |
| Training Hardware | NVIDIA GeForce RTX 3050 (FP16) |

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

# 3. Launch the Streamlit application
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
