# Project Documentation

## 1. Title
**Explainable Indian Sign Language (ISL) Recognition and Emergency Alert System Using Transfer Learning**

---

## 2. Abstract
Communication barriers faced by deaf and speech-impaired individuals become especially critical during medical, fire, or personal safety emergencies. This project presents an **Explainable AI (XAI)** system for **Indian Sign Language (ISL)** alphabet recognition (A–Z) and emergency communication, aligned with **UN Sustainable Development Goal 10 (Reduced Inequalities)** and **SDG 3 (Good Health and Well-Being)**. Using two-stage **transfer learning** on a pre-trained **MobileNetV2** convolutional neural network over 15,600 ISL hand-gesture images (80% training, 10% validation, 10% testing), the model achieves **100.00% test accuracy** and **1.0000 Macro F1-score**. To ensure model transparency and address the consequences of misclassifications in high-stakes emergency scenarios, we integrate **Grad-CAM** and **LIME** for local visual explanations, **t-SNE** for 1280-D latent-space representation analysis, confidence thresholding, Text-to-Speech synthesis, and a **human-in-the-loop SOS confirmation gate** inside an interactive Streamlit web application.

---

## 3. Introduction
Sign language is the primary mode of communication for millions of deaf and hard-of-hearing individuals. In India, **Indian Sign Language (ISL)** serves as the standard visual-gestural language, yet most public emergency responders, hospital staff, and bystanders cannot interpret it. Deep learning models can bridge this gap by translating hand gestures into text and speech in real time.

However, deploying "black-box" neural networks in emergency communication carries serious risks: a false positive could trigger an unnecessary emergency dispatch, while a false negative could delay critical help. Therefore, combining **Pre-trained Deep Learning (Transfer Learning)** with **Explainable AI (Grad-CAM, LIME)** and **safety confirmation mechanisms** is essential for trustworthy assistive AI.

---

## 4. Objectives
1. **SDG Alignment:** Build an accessible assistive communication tool supporting **SDG 10 (Reduced Inequalities)** and **SDG 3 (Good Health and Well-Being)**.
2. **Dataset Curation:** Organize a balanced 26-class (A–Z) Indian Sign Language dataset into deterministic 80/10/10 `train / val / test` splits (`12,480 / 1,560 / 1,560` images).
3. **Transfer Learning & Fine-Tuning:** Train a lightweight `MobileNetV2` architecture (`IMAGENET1K_V2` weights) using two-stage transfer learning suitable for edge/laptop deployment.
4. **Representation Learning Analysis:** Visualize the learned 1280-dimensional penultimate embeddings using **t-SNE** to verify class separability.
5. **Explainability & Safety:** Integrate **Grad-CAM** and **LIME** to verify that predictions rely on hand/finger geometry rather than background noise, and enforce confidence warnings + manual SOS confirmation.
6. **Interactive Deployment:** Deliver a working Streamlit web application with image upload, webcam capture, Text-to-Speech (`pyttsx3`), and emergency keyword detection (`HELP`, `DOCTOR`, `PAIN`, `FIRE`, `POLICE`, `SOS`).

---

## 5. Methodology
### 5.1 Dataset & Preprocessing
- **Source:** Indian Sign Language (ISL) A–Z RGB image dataset (600 images per class, 26 classes, 15,600 total images).
- **Split:** Stratified deterministic split (`seed=42`) into 80% Train (12,480), 10% Validation (1,560), and 10% Test (1,560).
- **Augmentation & Normalization:** Training images undergo `RandomResizedCrop(224, scale=(0.85, 1.0))`, `RandomRotation(15)`, and `ColorJitter` before ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

### 5.2 Model Architecture & Two-Stage Training (`src/train.py`)
- **Backbone:** Pre-trained `MobileNetV2` (`IMAGENET1K_V2`).
- **Classification Head:** `Dropout(p=0.3)` + `Linear(1280, 26)` with label smoothing (`0.05`).
- **Stage 1 (2 Epochs):** Backbone frozen; classifier head trained with `AdamW (lr=1e-3)`.
- **Stage 2 (2 Epochs):** Top 4 inverted residual blocks unfrozen; fine-tuned with `AdamW (lr=2e-4)` and `CosineAnnealingLR` using FP16 mixed precision on NVIDIA RTX 3050 GPU.

### 5.3 Explainable AI (XAI) & Safety Layer (`src/xai_utils.py`, `app.py`)
- **Grad-CAM:** Computes gradient-weighted activation maps from `model.features[-1]` to highlight salient finger/palm regions.
- **LIME:** Perturbs image superpixels (`200–250` samples) to identify positive visual regions supporting the predicted class.
- **t-SNE:** Projects 1280-D test embeddings into 2D (`perplexity=30`, PCA init).
- **Emergency Safety Gate:** Predictions below 70% confidence raise a verification warning; detected emergency keywords require explicit user confirmation before logging an SOS alert.

---

## 6. Results (Input and Output Snapshots)

### 6.1 Quantitative Evaluation & Foundational Model Benchmark (`outputs/benchmark_results.json`)
| Architecture | Test Accuracy | Macro F1 | Parameters | Latency (ms) | Webcam FPS |
| --- | --- | --- | --- | --- | --- |
| **MobileNetV2** | `99.38%` | `0.9938` | `2.26M` | `13.43 ms` | **74.5 FPS** |
| **EfficientNet-B0** | `99.50%` | `0.9950` | `4.04M` | `18.15 ms` | `55.1 FPS` |
| **ResNet50** | `99.57%` | `0.9957` | `23.56M` | `20.73 ms` | `48.2 FPS` |

- **Autoencoder OOD ("No-Sign") Guard:** `val p99 MSE = 0.0086`, OOD threshold = `0.0130`, OOD noise `MSE = 0.0927`.
- **XAI Faithfulness (Top-20% Grad-CAM Deletion Drop):** `H: 85.35%`, `E: 49.55%`, `L: 62.16%`, `P: 87.70%`.
- **Mamdani Fuzzy Inference System (`src/fuzzy_gate.py`):** Smoothly fuses softmax confidence + frame-hold streak for hands-free auto-append.

![Model Benchmark Comparison](../outputs/model_benchmark.png)

### 6.2 Training Curves & Confusion Matrix
![Training and Validation Curves](../outputs/training_history.png)

![Test Set Confusion Matrix](../outputs/confusion_matrix.png)

### 6.3 Latent Space Representation (t-SNE)
![t-SNE Latent Space](../outputs/tsne_latent_space.png)

### 6.4 Explainable AI Input/Output Snapshots (Grad-CAM & LIME for "H-E-L-P")
![XAI Snapshots for HELP](../outputs/xai_help_snapshots.png)

*(Add screenshots of the running Streamlit app from `streamlit run app.py` here for your final PDF/Word submission.)*

---

## 7. Links of the Post
- **GitHub Repository:** https://github.com/Rohitpvt/Sign-Language-Detection-Model
- **LinkedIn Post:** `<INSERT YOUR LINKEDIN POST LINK HERE>`
