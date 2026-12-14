# Project Documentation

## 1. Title
**Explainable Dual-Convention Sign Language (ISL + ASL) Recognition and Emergency Alert System Using Transfer Learning, MediaPipe Landmarks, and Explainable AI**

---

## 2. Abstract
Communication barriers faced by deaf and speech-impaired individuals become life-threatening during medical, fire, or personal safety emergencies. This project presents a real-time **Explainable AI (XAI)** assistive communication system for **Indian Sign Language (2-handed ISL)** and **American Sign Language (1-handed ASL)** alphabet recognition (`A–Z`), aligned with **UN Sustainable Development Goal 10 (Reduced Inequalities)** and **UN SDG 3 (Good Health and Well-Being)**.

Our hybrid recognition pipeline combines: (1) a two-stage domain-randomized **MobileNetV2** convolutional neural network (`99.38%` unified test accuracy, `74.5 FPS`), (2) **MediaPipe 21-keypoint 3D hand landmark** extraction (`136-D` translation/scale-invariant features) paired with a PyTorch **LandmarkMLP** (`99.30%` test accuracy) and **LandmarkBiLSTM** (`99.24%` test accuracy), (3) a **32-D Convolutional Autoencoder** for Out-of-Distribution ("No-Sign") rejection (`100%` noise rejection), and (4) a **Mamdani Fuzzy Inference System** for steady-sign auto-append. We further benchmark `MobileNetV2` against `EfficientNet-B0` (`99.50%`) and `ResNet50` (`99.57%`), and validate cross-dataset adaptability on **Kaggle Sign Language MNIST** (`27,455` train / `7,172` test, reaching **`99.82%` test accuracy**). To mitigate the consequences of misclassifications in high-stakes emergency scenarios, the system integrates **Grad-CAM**, **LIME**, **SHAP**, quantitative **Deletion Faithfulness** (`85.35%–87.70%` drop on `H`/`P`), **Google AI Studio (Gemini) / offline bilingual (English & Hindi)** emergency contextualization, **Bidirectional Text-to-ISL** responder replies, and a **human-in-the-loop SOS confirmation gate** inside a clinical **Meridyn Precision** FastAPI web interface.

---

## 3. Introduction
Sign language is the primary mode of communication for millions of deaf and hard-of-hearing individuals. In India, **Indian Sign Language (ISL)** predominantly uses two-handed alphabet gestures, while **American Sign Language (ASL)** uses one-handed gestures; however, most public emergency responders, hospital staff, and bystanders cannot interpret either.

Deploying opaque "black-box" deep learning models in emergency communication introduces two critical failure modes: **false positives** (accidental SOS alerts from background clutter or random movement) and **false negatives** (missed distress signals due to lighting or signer variation). Therefore, this project integrates **Transfer Learning (Unit 4)**, **Representation Learning & Sequence Modeling (Units 1–2)**, **Explainable AI (Unit 3)**, and **safety-gated human-in-the-loop alerting** into a single production-grade application.

---

## 4. Objectives
1. **SDG Alignment:** Build an inclusive emergency communication system supporting **UN SDG 10 (Reduced Inequalities)** and **UN SDG 3 (Good Health and Well-Being)**.
2. **Multi-Dataset Curation:** Combine 2-handed ISL (`15,600` images), 1-handed ASL (`Vishesta`, `208` images), and Kaggle Sign Language MNIST (`34,627` images) for broad sign coverage.
3. **Transfer Learning & Model Benchmarking (Unit 4):** Fine-tune `MobileNetV2` with webcam domain randomization and benchmark it against `EfficientNet-B0` and `ResNet50` on accuracy, parameter count, and real-time FPS.
4. **Background-Invariant Landmark & Sequence Modeling (Units 1–2):** Extract 21-keypoint MediaPipe hand skeletons (`136-D`) to train `LandmarkMLP` and `LandmarkBiLSTM`, alongside a `32-D` Convolutional Autoencoder for OOD rejection and a Mamdani Fuzzy Inference Gate.
5. **Explainability & Quantitative Faithfulness (Unit 3):** Provide **Grad-CAM**, **LIME**, **SHAP**, **t-SNE** latent-space visualization, and **Top-20% Deletion Faithfulness** scoring.
6. **Bidirectional Emergency Deployment:** Deliver a **Meridyn Precision** FastAPI web UI (`server.py`, `web/index.html`) and Streamlit app (`app.py`) with live webcam skeleton tracking, few-shot personal calibration, emergency autocomplete, bilingual EN/HI Gemini/offline alerts, Text-to-Speech, and Responder Text $\rightarrow$ ISL visual translation.

---

## 5. Methodology

### 5.1 Datasets & Preprocessing
- **Unified RGB Dataset (`src/prepare_dataset.py`):** `19,578` images across `26` classes (`A–Z`), split into `16,380` train / `1,586` val / `1,612` test, combining 2-handed ISL (`granthgg`) and 1-handed ASL (`Vishesta`).
- **Kaggle Sign Language MNIST (`src/evaluate_and_train_mnist.py`):** `27,455` train and `7,172` test `28×28` grayscale ASL images evaluated zero-shot and fine-tuned.
- **Domain Randomization (`src/train.py`):** `RandomResizedCrop(224, scale=(0.75, 1.0))`, `RandomAffine`, `RandomPerspective`, `ColorJitter`, `RandomAutocontrast`, `RandomGrayscale`, `GaussianBlur`, and `RandomErasing`.

### 5.2 Model Architectures
- **MobileNetV2 Transfer Learning (`src/train.py`):** `IMAGENET1K_V2` backbone with `Dropout(0.3)` + `Linear(1280, 26)` head, trained in two stages (frozen head $\rightarrow$ top-6 blocks fine-tuned with `AdamW`, `CosineAnnealingLR`, FP16 mixed precision).
- **MediaPipe 21-Keypoint Hybrid (`src/landmark_utils.py`, `src/train_landmarks.py`, `src/hybrid_predictor.py`):** Extracts up to 2 hands (`136-D` wrist-centered, scale-normalized coordinates + fingertip-to-wrist distances) to train `LandmarkMLP` (`136→256→128→26`) and `LandmarkBiLSTM` (`8`-frame sequences). Live webcam predictions fuse `0.55 × LandmarkMLP + 0.45 × MobileNetV2(tight_hand_crop)` plus optional cosine-similarity few-shot calibration (`/api/calibrate`).
- **Convolutional Autoencoder OOD Guard (`src/train_autoencoder.py`):** `64×64` $\rightarrow$ `32-D` bottleneck autoencoder calibrated on valid gestures (`val p99 MSE = 0.008643`, webcam `ood_threshold = 0.055`, rejecting `50/50` synthetic noise frames at `MSE = 0.0927`).
- **Mamdani Fuzzy Gate (`src/fuzzy_gate.py`):** Combines softmax confidence and frame-hold streak ratio into `AUTO_APPEND`, `HOLD_VERIFY`, or `REJECT`.

### 5.3 Explainability & Emergency Communication (`src/xai_utils.py`, `src/sequence_emergency.py`)
- **Grad-CAM, LIME & SHAP:** Visualizes causal finger/palm regions and evaluates **Deletion Faithfulness** (confidence drop after masking top 20% Grad-CAM pixels).
- **t-SNE:** Projects 1280-D MobileNetV2 embeddings into 2D (`outputs/tsne_latent_space.png`).
- **Emergency Contextualizer & Bidirectional Responder:** Detects `HELP`, `DOCTOR`, `PAIN`, `FIRE`, `POLICE`, `SOS`; computes character-level sequence attention; generates English + Hindi alerts via **Google AI Studio (`gemini-2.5-flash`)** or offline fallback; and translates responder replies into visual ISL cards (`/api/text_to_isl`).

---

## 6. Results (Input and Output Snapshots)

### 6.1 Foundational Model Benchmark (`outputs/benchmark_results.json`)
| Architecture | Test Accuracy (Unified ISL+ASL) | Macro F1 | Parameters | Latency (ms) | Webcam Speed |
| --- | --- | --- | --- | --- | --- |
| **MobileNetV2 (Primary)** | `99.38%` (`1602/1612`) | `0.9938` | **`2.26M`** | **`13.43 ms`** | **`74.5 FPS`** |
| **EfficientNet-B0** | `99.50%` | `0.9950` | `4.04M` | `18.15 ms` | `55.1 FPS` |
| **ResNet50** | **`99.57%`** | **`0.9957`** | `23.56M` | `20.73 ms` | `48.2 FPS` |

### 6.2 Multi-Dataset & Landmark Evaluation
| Model / Dataset | Metric | Observed Result |
| --- | --- | --- |
| **MobileNetV2 (2-Handed ISL Test, 1,560 imgs)** | Test Accuracy | **`100.00%` (`1560/1560`)** |
| **MobileNetV2 (1-Handed ASL `Vishesta`, 208 imgs)** | Top-1 / Top-3 | **`93.75%`** / **`99.52%`** |
| **MediaPipe `LandmarkMLP` (`1,570` test skeletons)** | Val / Test Accuracy | **`99.81%`** / **`99.30%`** |
| **MediaPipe `LandmarkBiLSTM` (`1,570` test seqs)** | Test Accuracy | **`99.24%`** |
| **Sign Language MNIST (`7,172` test imgs)** | Zero-Shot $\rightarrow$ Fine-Tuned | `19.70%` $\rightarrow$ **`99.82%` (`7159/7172`)** |
| **Autoencoder OOD Noise Rejection (`50` frames)** | Rejection Rate | **`100.0%` (`50/50`)** |

### 6.3 XAI Deletion Faithfulness (`outputs/xai_faithfulness.json`)
| Letter | Original Confidence | After Top-20% Grad-CAM Deletion | Faithfulness Drop |
| --- | --- | --- | --- |
| **H** | `87.42%` | `2.06%` | **`85.35%`** |
| **E** | `81.93%` | `32.39%` | **`49.55%`** |
| **L** | `91.46%` | `29.29%` | **`62.16%`** |
| **P** | `95.24%` | `7.54%` | **`87.70%`** |

### 6.4 Visual Output Snapshots
![Model Benchmark Comparison](../outputs/model_benchmark.png)

![Training and Validation Curves](../outputs/training_history.png)

![Test Set Confusion Matrix](../outputs/confusion_matrix.png)

![t-SNE Latent Space](../outputs/tsne_latent_space.png)

![XAI Snapshots: Grad-CAM, LIME & SHAP for H-E-L-P](../outputs/xai_help_snapshots.png)

*(Insert your live Meridyn Precision Web UI & webcam screenshots from `http://127.0.0.1:8000` here when exporting to PDF/Word.)*

---

## 7. Links of the Post
- **GitHub Repository:** https://github.com/Rohitpvt/Sign-Language-Detection-Model
- **LinkedIn Post:** `<INSERT YOUR LINKEDIN POST LINK HERE>`
