"""Generate formatted academic research paper (.docx) for the Sign Language XAI project."""

from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DOCX_PATH = PROJECT_ROOT / "docs" / "PROJECT_REPORT.docx"


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def add_heading_styled(doc: Document, text: str, level: int = 1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    return h


def add_body(doc: Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.name = "Calibri"
        r_b.font.size = Pt(11)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    return p


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        set_cell_shading(hdr_cells[i], "1F2937")
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.name = "Calibri"
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = "F9FAFB" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            row_cells[c_idx].text = val
            set_cell_shading(row_cells[c_idx], bg)
            for p in row_cells[c_idx].paragraphs:
                for r in p.runs:
                    r.font.name = "Calibri"
                    r.font.size = Pt(10)
    doc.add_paragraph()


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)


def build_docx() -> None:
    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)

    # Title Block
    p_tag = doc.add_paragraph()
    p_tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_tag = p_tag.add_run("ADVANCE MACHINE LEARNING — SDG PROJECT RESEARCH PAPER")
    r_tag.bold = True
    r_tag.font.name = "Calibri"
    r_tag.font.size = Pt(10)
    r_tag.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run(
        "Explainable Dual-Convention Sign Language (ISL + ASL) Recognition and Emergency Alert System "
        "Using Transfer Learning, MediaPipe Landmarks, and Explainable AI"
    )
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    p_sdg = doc.add_paragraph()
    p_sdg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sdg.paragraph_format.space_after = Pt(14)
    r_sdg = p_sdg.add_run("UN SDG Alignment: SDG 10 (Reduced Inequalities) & SDG 3 (Good Health and Well-Being)")
    r_sdg.italic = True
    r_sdg.font.name = "Calibri"
    r_sdg.font.size = Pt(10.5)

    # 1. Abstract
    add_heading_styled(doc, "1. Abstract", level=1)
    add_body(
        doc,
        "Communication barriers faced by deaf and speech-impaired individuals become critical during medical, "
        "fire, or personal safety emergencies. This paper presents a real-time Explainable AI (XAI) assistive "
        "communication system for Indian Sign Language (2-handed ISL) and American Sign Language (1-handed ASL) "
        "alphabet recognition (A–Z), aligned with UN Sustainable Development Goal 10 (Reduced Inequalities) and "
        "SDG 3 (Good Health and Well-Being). Our hybrid recognition pipeline combines: (1) a two-stage "
        "domain-randomized MobileNetV2 convolutional neural network (99.38% unified test accuracy, 74.5 FPS), "
        "(2) MediaPipe 21-keypoint 3D hand landmark extraction (136-D translation/scale-invariant features) paired "
        "with a PyTorch LandmarkMLP (99.30% test accuracy) and LandmarkBiLSTM (99.24% test accuracy), "
        "(3) a 32-D Convolutional Autoencoder for Out-of-Distribution ('No-Sign') rejection (100% noise rejection), "
        "and (4) a Mamdani Fuzzy Inference System for steady-sign auto-append. We benchmark MobileNetV2 against "
        "EfficientNet-B0 (99.50%) and ResNet50 (99.57%), and validate cross-dataset adaptability on Kaggle Sign "
        "Language MNIST (27,455 train / 7,172 test, reaching 99.82% test accuracy). To mitigate the consequences "
        "of poor predictions in high-stakes emergencies, the system integrates Grad-CAM, LIME, SHAP, quantitative "
        "Deletion Faithfulness (85.35%–87.70% drop on H/P), Google AI Studio (Gemini) / offline bilingual (English "
        "& Hindi) emergency contextualization, Bidirectional Text-to-ISL responder replies, and a human-in-the-loop "
        "SOS confirmation gate inside a FastAPI web interface.",
    )

    # 2. Introduction
    add_heading_styled(doc, "2. Introduction", level=1)
    add_body(
        doc,
        "Sign language is the primary visual-gestural mode of communication for millions of deaf and "
        "hard-of-hearing individuals worldwide. In India, Indian Sign Language (ISL) predominantly employs "
        "two-handed alphabet gestures, whereas American Sign Language (ASL) uses one-handed gestures. However, "
        "most emergency responders, hospital staff, and bystanders cannot interpret sign language, creating severe "
        "delays during urgent situations.",
    )
    add_body(
        doc,
        "While deep convolutional neural networks can translate hand gestures into text and speech, deploying "
        "opaque 'black-box' classifiers in emergency alerting introduces serious risks: false positives can "
        "trigger unnecessary emergency dispatches from background clutter, while false negatives can delay "
        "critical help. Addressing these challenges requires combining Pre-trained Transfer Learning (Unit 4), "
        "Representation & Sequence Learning (Units 1–2), Explainable AI (Unit 3), and human-in-the-loop safety gates.",
    )

    # 3. Objectives
    add_heading_styled(doc, "3. Objectives", level=1)
    objectives = [
        ("UN SDG Alignment: ", "Build an accessible assistive communication system supporting SDG 10 (Reduced Inequalities) and SDG 3 (Good Health and Well-Being)."),
        ("Multi-Dataset Curation: ", "Unify 2-handed ISL (15,600 images), 1-handed ASL (Vishesta, 208 images), and Kaggle Sign Language MNIST (34,627 images)."),
        ("Transfer Learning & Benchmarking (Unit 4): ", "Fine-tune MobileNetV2 with webcam domain randomization and benchmark against EfficientNet-B0 and ResNet50 on accuracy, parameters, and FPS."),
        ("Landmark, Sequence & OOD Learning (Units 1–2): ", "Extract 21-keypoint MediaPipe hand skeletons (136-D) for LandmarkMLP and LandmarkBiLSTM, alongside a 32-D Autoencoder OOD guard and Mamdani Fuzzy Gate."),
        ("Explainability & Faithfulness (Unit 3): ", "Integrate Grad-CAM, LIME, SHAP, t-SNE latent-space visualization, and Top-20% Deletion Faithfulness evaluation."),
        ("Bidirectional Emergency Web App: ", "Deploy a FastAPI web application with live webcam skeleton tracking, few-shot calibration, emergency autocomplete, bilingual EN/HI Gemini/offline alerts, and Text-to-ISL responder cards."),
    ]
    for pref, desc in objectives:
        add_body(doc, desc, bold_prefix=f"• {pref}")

    # 4. Methodology
    add_heading_styled(doc, "4. Methodology", level=1)
    add_heading_styled(doc, "4.1 Dataset Preparation & Domain Randomization", level=2)
    add_body(
        doc,
        "The unified RGB dataset (src/prepare_dataset.py) merges 15,600 2-handed ISL images (600/class across A–Z) "
        "with 1-handed ASL images (Vishesta, 8/class) into deterministic splits: 16,380 train, 1,586 validation, "
        "and 1,612 test images. Training applies strong webcam domain randomization: RandomResizedCrop(224), "
        "RandomAffine, RandomPerspective, ColorJitter, RandomAutocontrast, RandomGrayscale, GaussianBlur, and RandomErasing. "
        "Additionally, Kaggle Sign Language MNIST (27,455 train / 7,172 test 28×28 grayscale images) is used for "
        "cross-domain validation and fine-tuning.",
    )

    add_heading_styled(doc, "4.2 Hybrid Recognition, OOD Guard & Fuzzy Gate", level=2)
    add_body(
        doc,
        "1) Transfer Learning CNN (src/train.py): Pre-trained MobileNetV2 (IMAGENET1K_V2) with Dropout(0.25–0.3) "
        "and Linear(1280, 26) head trained via two-stage transfer learning and cosine polishing.\n"
        "2) MediaPipe 21-Keypoint Landmarks (src/landmark_utils.py, src/train_landmarks.py): Extracts up to 2 hands "
        "(136-D wrist-centered, scale-normalized coordinates + fingertip-to-wrist distances) to train LandmarkMLP "
        "(136→256→128→26) and temporal LandmarkBiLSTM. Live webcam inference fuses 0.55×LandmarkMLP + "
        "0.45×MobileNetV2(tight hand crop) with optional few-shot cosine calibration (/api/calibrate).\n"
        "3) Convolutional Autoencoder OOD Guard (src/train_autoencoder.py): A 32-D bottleneck autoencoder rejects "
        "non-hand frames (webcam threshold = 0.055; 100% synthetic noise rejection).\n"
        "4) Mamdani Fuzzy Inference Gate (src/fuzzy_gate.py): Combines softmax confidence and frame-hold streak "
        "into AUTO_APPEND, HOLD_VERIFY, or REJECT.",
    )

    add_heading_styled(doc, "4.3 Explainable AI & Bidirectional Emergency Contextualizer", level=2)
    add_body(
        doc,
        "Visual explanations are generated using Grad-CAM (model.features[-1]), LIME superpixels, and SHAP "
        "PartitionExplainer (src/xai_utils.py), quantitatively evaluated via Top-20% Deletion Faithfulness. "
        "Recognized sequences trigger character-level sequence attention and bilingual English/Hindi responder alerts "
        "via Google AI Studio (gemini-2.5-flash) or offline templates (src/sequence_emergency.py), requiring explicit "
        "human-in-the-loop SOS confirmation. Responders can also type replies translated into visual ISL cards.",
    )

    # 5. Results (Input and Output Snapshots)
    add_heading_styled(doc, "5. Results (Input and Output Snapshots)", level=1)
    add_heading_styled(doc, "5.1 Foundational Model Benchmark (Unified ISL + ASL Test Set)", level=2)
    add_table(
        doc,
        ["Architecture", "Test Accuracy", "Macro F1", "Params", "Latency (ms)", "Webcam FPS"],
        [
            ["MobileNetV2 (Primary)", "99.38% (1602/1612)", "0.9938", "2.26M", "13.43 ms", "74.5 FPS"],
            ["EfficientNet-B0", "99.50%", "0.9950", "4.04M", "18.15 ms", "55.1 FPS"],
            ["ResNet50", "99.57%", "0.9957", "23.56M", "20.73 ms", "48.2 FPS"],
        ],
    )

    add_heading_styled(doc, "5.2 Multi-Dataset, Landmark & XAI Faithfulness Summary", level=2)
    add_table(
        doc,
        ["Model / Evaluation Benchmark", "Metric", "Observed Result"],
        [
            ["MobileNetV2 — 2-Handed ISL Test (1,560 imgs)", "Test Accuracy", "100.00% (1560/1560)"],
            ["MobileNetV2 — 1-Handed ASL Vishesta (208 imgs)", "Top-1 / Top-3", "93.75% / 99.52%"],
            ["MediaPipe LandmarkMLP (1,570 test skeletons)", "Val / Test Acc", "99.81% / 99.30%"],
            ["MediaPipe LandmarkBiLSTM (1,570 test seqs)", "Test Accuracy", "99.24%"],
            ["Kaggle Sign Language MNIST (7,172 test imgs)", "Zero-Shot -> Fine-Tuned", "19.70% -> 99.82% (7159/7172)"],
            ["Autoencoder OOD Noise Guard (50 noise frames)", "Rejection Rate", "100.0% (50/50)"],
            ["Grad-CAM Deletion Faithfulness (H / E / L / P)", "Confidence Drop", "85.35% / 49.55% / 62.16% / 87.70%"],
        ],
    )

    add_heading_styled(doc, "5.3 Input & Output Visual Snapshots", level=2)
    add_figure(doc, OUTPUT_DIR / "xai_help_snapshots.png", "Figure 1: Input & Output XAI Snapshots for Emergency Keyword 'H-E-L-P' (Input, Grad-CAM, LIME, SHAP).", 6.3)
    add_figure(doc, OUTPUT_DIR / "model_benchmark.png", "Figure 2: Foundational CNN Benchmark — Test Accuracy vs. Webcam Inference Speed (FPS).", 6.0)
    add_figure(doc, OUTPUT_DIR / "training_history.png", "Figure 3: Two-Stage Transfer Learning Training & Validation Loss/Accuracy Curves.", 6.0)
    add_figure(doc, OUTPUT_DIR / "tsne_latent_space.png", "Figure 4: t-SNE Projection of 1280-D MobileNetV2 Test Embeddings Across 26 Classes.", 5.8)
    add_figure(doc, OUTPUT_DIR / "confusion_matrix.png", "Figure 5: Held-Out Test Set Confusion Matrix (A–Z).", 5.8)

    # 6. Links of the Post
    add_heading_styled(doc, "6. Links of the Post", level=1)
    add_body(doc, "https://github.com/Rohitpvt/Sign-Language-Detection-Model", bold_prefix="GitHub Repository: ")
    add_body(doc, "<INSERT YOUR LINKEDIN POST LINK HERE>", bold_prefix="LinkedIn Post: ")

    doc.save(str(DOCX_PATH))
    print(f"Saved Word report: {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build_docx()
