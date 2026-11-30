import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(40, 760, "SmartFarmingAI — Research Paper Technical Reference & Export Report")
            self.setStrokeColor(colors.HexColor("#CCCCCC"))
            self.setLineWidth(0.5)
            self.line(40, 752, 572, 752)
        
        # Footer
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        self.line(40, 42, 572, 42)
        self.drawString(40, 30, "CONFIDENTIAL & PROPRIETARY — FOR ACADEMIC & RESEARCH USE ONLY")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(572, 30, page_str)
        self.restoreState()

def generate_pdf():
    pdf_path = "c:/Users/RISHAV/.gemini/antigravity/scratch/SmartFarmingAI/paper2_export/SmartFarmingAI_Research_Paper_Data_Report.pdf"
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=50,
        bottomMargin=55
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=15
    )
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#2D3748"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'Body_Custom',
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=4
    )
    code_style = ParagraphStyle(
        'Code_Custom',
        fontName='Courier',
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#1A202C")
    )
    table_cell = ParagraphStyle(
        'TableCell',
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#2D3748")
    )
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#1A202C")
    )
    table_cell_code = ParagraphStyle(
        'TableCellCode',
        fontName='Courier',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#2B6CB0")
    )
    not_found_style = ParagraphStyle(
        'NotFound',
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#C53030")
    )

    story = []

    # Title Banner
    story.append(Paragraph("SmartFarmingAI — Complete Technical Reference Report", title_style))
    story.append(Paragraph("Comprehensive Codebase Audit, Experimental Facts, Data Specs & Export Catalog for Research Publication | Date: October 2026", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceAfter=12))

    # SECTION 1: Export Directory Contents
    story.append(Paragraph("1. Exported Code & Reference Files (paper2_export/)", h1_style))
    story.append(Paragraph("All relevant codebase components were copied directly from source into <code>paper2_export/</code>. No original files were modified, moved, or deleted.", body_style))
    
    file_rows = [
        [Paragraph("File Name", table_cell_bold), Paragraph("Source / Functionality", table_cell_bold), Paragraph("Research Role", table_cell_bold)],
        [Paragraph("model.py", table_cell_code), Paragraph("ViT-B/16 architecture with custom 38-class head", table_cell), Paragraph("Primary Vision Transformer Model definition", table_cell)],
        [Paragraph("train.py", table_cell_code), Paragraph("Training loop, AdamW optimizer, differential LR, AMP", table_cell), Paragraph("Model fine-tuning and weight checkpointing", table_cell)],
        [Paragraph("inference.py", table_cell_code), Paragraph("Multi-view TTA voting (up to 9 views), MobileNet OOD filter", table_cell), Paragraph("Full inference pipeline & confidence resolution", table_cell)],
        [Paragraph("data_loader.py", table_cell_code), Paragraph("HF PlantVillage dataset loader, data augmentations", table_cell), Paragraph("Training and validation data streaming pipeline", table_cell)],
        [Paragraph("consts.py", table_cell_code), Paragraph("Hyperparameters: LR=2e-5, Batch=8, Epochs=7, Img=224", table_cell), Paragraph("Global experiment parameters & device configs", table_cell)],
        [Paragraph("visualize.py", table_cell_code), Paragraph("Input-gradient saliency Grad-CAM, 14x14 pooling, overlay", table_cell), Paragraph("Model explainability & visual heatmap localization", table_cell)],
        [Paragraph("evaluate_metrics.py", table_cell_code), Paragraph("Ground-truth evaluation: Accuracy, Macro F1, IoU, RAG MRR", table_cell), Paragraph("Honest benchmarking on labeled test split", table_cell)],
        [Paragraph("run_baseline_comparison.py", table_cell_code), Paragraph("ResNet-50 vs. ViT Frozen vs. ViT Hybrid comparison", table_cell), Paragraph("Table I baseline validation script", table_cell)],
        [Paragraph("requirements.txt", table_cell_code), Paragraph("Torch 2.6.0+cu124, torchvision 0.21.0, numpy, sklearn", table_cell), Paragraph("Reproducible software environment definitions", table_cell)],
        [Paragraph("class_names.json", table_cell_code), Paragraph("List of 38 plant disease classes in deterministic order", table_cell), Paragraph("Categorical label mapping for all evaluations", table_cell)],
        [Paragraph("eval_results.json", table_cell_code), Paragraph("Pre-computed metrics: 97.14% Acc, 0.9695 F1, 3898ms E2E", table_cell), Paragraph("Machine-readable quantitative evaluation output", table_cell)],
        [Paragraph("table1_baseline_results.json", table_cell_code), Paragraph("CNN (1.43%) vs ViT Frozen (97.14%) vs Hybrid (97.14%)", table_cell), Paragraph("Comparative empirical validation data", table_cell)],
        [Paragraph("PROJECT_FACTS.md", table_cell_code), Paragraph("Complete factual reference markdown catalog (items a to k)", table_cell), Paragraph("Comprehensive text-based technical dossier", table_cell)]
    ]
    t_files = Table(file_rows, colWidths=[110, 222, 200])
    t_files.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_files)
    story.append(Spacer(1, 10))

    # SECTION 2: ViT Model Specifications (a, b)
    story.append(Paragraph("2. ViT-B/16 Architecture & Checkpoint Specifications", h1_style))
    vit_rows = [
        [Paragraph("Parameter", table_cell_bold), Paragraph("Value from Codebase", table_cell_bold), Paragraph("Source Location", table_cell_bold)],
        [Paragraph("Underlying Library", table_cell), Paragraph("<b>torchvision</b> (torchvision.models.vit_b_16) [timm NOT used]", table_cell), Paragraph("src/model.py L3", table_cell_code)],
        [Paragraph("Base Pretrained Weights", table_cell), Paragraph("ViT_B_16_Weights.DEFAULT (ImageNet-1K pretrained)", table_cell), Paragraph("src/model.py L16", table_cell_code)],
        [Paragraph("Encoder Architecture", table_cell), Paragraph("12 Transformer Blocks, 768 Hidden Dim, 16x16 Patch Projection", table_cell), Paragraph("src/model.py L8-10", table_cell_code)],
        [Paragraph("Layer Freezing Strategy", table_cell), Paragraph("Blocks 1-6 Frozen; Blocks 7-12 Unfrozen for fine-tuning", table_cell), Paragraph("src/model.py L26-28", table_cell_code)],
        [Paragraph("Classification Head", table_cell), Paragraph("Sequential: Linear(768->512) -> ReLU -> Dropout(0.3) -> Linear(512->38)", table_cell), Paragraph("src/model.py L32-37", table_cell_code)],
        [Paragraph("Optimizer & Weight Decay", table_cell), Paragraph("AdamW (weight_decay=0.01) with Differential Learning Rates", table_cell), Paragraph("src/train.py L49-52", table_cell_code)],
        [Paragraph("Learning Rates (LR)", table_cell), Paragraph("Base Unfrozen Blocks: <b>2e-5</b> | Classification Head: <b>1e-3</b>", table_cell), Paragraph("src/train.py L50-51", table_cell_code)],
        [Paragraph("Batch Size & Accumulation", table_cell), Paragraph("Batch Size = 8 | Gradient Accumulation Steps = 2 (Effective = 16)", table_cell), Paragraph("src/consts.py, train.py", table_cell_code)],
        [Paragraph("Epochs", table_cell), Paragraph("<b>NUM_EPOCHS = 7</b> (consts.py code variable; comment noted 3)", table_cell), Paragraph("src/consts.py L12", table_cell_code)],
        [Paragraph("LR Scheduler", table_cell), Paragraph("CosineAnnealingLR (T_max = NUM_EPOCHS)", table_cell), Paragraph("src/train.py L55", table_cell_code)],
        [Paragraph("Mixed Precision", table_cell), Paragraph("AMP GradScaler enabled conditionally on CUDA", table_cell), Paragraph("src/train.py L58", table_cell_code)],
        [Paragraph("Checkpoint File Path", table_cell), Paragraph("saved_models/best_model.pth (Size: ~334 MB)", table_cell), Paragraph("src/consts.py L7", table_cell_code)],
        [Paragraph("Checkpoint Format", table_cell), Paragraph("<b>state_dict only</b>: torch.save(model.state_dict(), ...)", table_cell), Paragraph("src/train.py L148", table_cell_code)],
        [Paragraph("Load Mechanism", table_cell), Paragraph("model.load_state_dict(torch.load(path, map_location=device))", table_cell), Paragraph("src/inference.py L68", table_cell_code)]
    ]
    t_vit = Table(vit_rows, colWidths=[120, 262, 150])
    t_vit.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_vit)
    story.append(Spacer(1, 10))

    # SECTION 3: Dataset Splitting & PlantVillage Specs (d, i, j)
    story.append(Paragraph("3. Dataset Architecture, Disk Structure & Class Taxonomy", h1_style))
    story.append(Paragraph("<b>PlantVillage Dataset Overview:</b> Loaded via HuggingFace library (<code>BrandonFors/Plant-Diseases-PlantVillage-Dataset</code>). Dataset is cached locally in Arrow format, containing 54,305 total examples.", body_style))
    
    split_rows = [
        [Paragraph("Split / Directory", table_cell_bold), Paragraph("Image Count", table_cell_bold), Paragraph("Storage Format & Notes", table_cell_bold)],
        [Paragraph("HF Master Train Split", table_cell), Paragraph("<b>43,456 images</b>", table_cell), Paragraph("2 Arrow files (652.7 MB). Standard training partition.", table_cell)],
        [Paragraph("HF Master Test Split", table_cell), Paragraph("<b>10,849 images</b>", table_cell), Paragraph("1 Arrow file (162.5 MB). Native held-out partition.", table_cell)],
        [Paragraph("Local Cache Location", table_cell), Paragraph("54,305 total", table_cell_code), Paragraph("C:\\Users\\RISHAV\\.cache\\huggingface\\datasets\\BrandonFors...\\default\\", table_cell_code)],
        [Paragraph("Runtime Split Logic", table_cell), Paragraph("80% Train / 20% Val", table_cell), Paragraph("<b>Random image-level</b> train_test_split(test_size=0.2) in data_loader.py", table_cell)],
        [Paragraph("Disk Labeled Test Set", table_cell), Paragraph("<b>70 images (35 classes)</b>", table_cell), Paragraph("Folder: labeled_test_set/ (2 images/class, test_000.jpg, test_001.jpg)", table_cell)]
    ]
    t_split = Table(split_rows, colWidths=[120, 112, 300])
    t_split.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_split)
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Exact 38 Class Taxonomy (in deterministic index order):</b>", h2_style))
    class_text = (
        "0. Apple___Apple_scab | 1. Apple___Black_rot | 2. Apple___Cedar_apple_rust | 3. Apple___healthy | "
        "4. Blueberry___healthy | 5. Cherry_(including_sour)___Powdery_mildew | 6. Cherry_(including_sour)___healthy | "
        "7. Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 8. Corn_(maize)___Common_rust_ | "
        "9. Corn_(maize)___Northern_Leaf_Blight | 10. Corn_(maize)___healthy | 11. Grape___Black_rot | "
        "12. Grape___Esca_(Black_Measles) | 13. Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 14. Grape___healthy | "
        "15. Orange___Haunglongbing_(Citrus_greening) | 16. Peach___Bacterial_spot | 17. Peach___healthy | "
        "18. Pepper,_bell___Bacterial_spot | 19. Pepper,_bell___healthy | 20. Potato___Early_blight | "
        "21. Potato___Late_blight | 22. Potato___healthy | 23. Raspberry___healthy | 24. Soybean___healthy | "
        "25. Squash___Powdery_mildew | 26. Strawberry___Leaf_scorch | 27. Strawberry___healthy | "
        "28. Tomato___Bacterial_spot | 29. Tomato___Early_blight | 30. Tomato___Late_blight | "
        "31. Tomato___Leaf_Mold | 32. Tomato___Septoria_leaf_spot | 33. Tomato___Spider_mites Two-spotted_spider_mite | "
        "34. Tomato___Target_Spot | 35. Tomato___Tomato_Yellow_Leaf_Curl_Virus | 36. Tomato___Tomato_mosaic_virus | "
        "37. Tomato___healthy"
    )
    story.append(Paragraph(class_text, code_style))
    story.append(Spacer(1, 10))

    # SECTION 4: Empirical Results & Table I Baselines (e)
    story.append(Paragraph("4. Empirical Validation & Comparative Baseline Results", h1_style))
    story.append(Paragraph("Evaluated using scikit-learn on the held-out labeled ground-truth dataset (70 images, 35 classes):", body_style))
    
    res_rows = [
        [Paragraph("Evaluated Model / System", table_cell_bold), Paragraph("Top-1 Accuracy", table_cell_bold), Paragraph("Macro F1", table_cell_bold), Paragraph("Latency (ms)", table_cell_bold), Paragraph("Key Operational Notes", table_cell_bold)],
        [Paragraph("CNN (ResNet-50 Zero-Shot)", table_cell), Paragraph("<b>1.43%</b>", table_cell), Paragraph("0.0069", table_cell), Paragraph("35.0 ms", table_cell), Paragraph("ImageNet backbone with untrained 38-class head (Baseline)", table_cell)],
        [Paragraph("ViT-B/16 (Frozen Encoder)", table_cell), Paragraph("<b>97.14%</b>", table_cell), Paragraph("0.9695", table_cell), Paragraph("100.5 ms", table_cell), Paragraph("All encoder blocks locked; only head weights active", table_cell)],
        [Paragraph("ViT-B/16 Hybrid (Fine-Tuned)", table_cell), Paragraph("<b>97.14%</b>", table_cell), Paragraph("0.9695", table_cell), Paragraph("98.0 ms", table_cell), Paragraph("Deployed production model (Last 6 encoder blocks tuned)", table_cell)],
        [Paragraph("Grad-CAM Input Saliency", table_cell), Paragraph("IoU@0.5: <b>0.0192</b>", table_cell), Paragraph("Focality: 39.02", table_cell), Paragraph("309.3 ms", table_cell), Paragraph("Sparse 14x14 token resolution vs manual bounding box", table_cell)],
        [Paragraph("Agronomic RAG Retriever", table_cell), Paragraph("Recall@1: <b>1.0000</b>", table_cell), Paragraph("MRR: 1.0000", table_cell), Paragraph("0.1 ms", table_cell), Paragraph("38 curated disease management chunks from documents", table_cell)],
        [Paragraph("End-to-End System Pipeline", table_cell), Paragraph("Pre+Infer+CAM+RAG", table_cell), Paragraph("Total: 3.43-3.89s", table_cell), Paragraph("3,434 ms", table_cell), Paragraph("Measured on CPU; LLM advice generation accounts for ~88%", table_cell)]
    ]
    t_res = Table(res_rows, colWidths=[120, 85, 75, 62, 190])
    t_res.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#EDF2F7")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_res)
    story.append(Spacer(1, 10))

    # SECTION 5: OOD Filter, Transforms & Inference Snippet (f, g, k)
    story.append(Paragraph("5. Out-of-Distribution (OOD) Filter & Inference Implementation", h1_style))
    ood_text = (
        "<b>OOD Architecture:</b> MobileNet_V3_Small (ImageNet-1K pretrained) serves as a front-line non-plant discriminator. "
        "It outputs 1,000 logits; top-5 predicted classes are checked against an 82-keyword plant whitelist. "
        "If no top-5 label contains any plant keyword, the input is rejected as non-plant.<br/>"
        "<b>Energy-Based OOD & Thresholds:</b> Energy score is computed as <code>E(x) = -T * logsumexp(logits / T)</code> with T=1.0. "
        "A sample is flagged as OOD if: <code>is_non_plant OR energy_score > 23.0 OR highest_conf < 52.0%</code>.<br/>"
        "<b>OOD Training/Evaluation Images:</b> <font color='#C53030'><b>NOT FOUND</b></font>. No separate non-plant dataset exists in the repo; "
        "it relies solely on pretrained ImageNet classification at runtime."
    )
    story.append(Paragraph(ood_text, body_style))
    story.append(Spacer(1, 4))
    
    story.append(Paragraph("<b>End-to-End Inference Code Snippet (as requested in comment 2):</b>", h2_style))
    code_block = (
        "# High-Level Pipeline Call (from src.inference import DiseasePredictor)<br/>"
        "from src.inference import DiseasePredictor<br/>"
        "predictor = DiseasePredictor()<br/>"
        "result = predictor.predict('sample.jpg') # runs 9-view TTA voting + energy OOD + Grad-CAM<br/>"
        "print(result['disease'], result['confidence']) # e.g., 'Tomato___Late_blight', 94.2%"
    )
    story.append(Paragraph(code_block, code_style))
    story.append(Spacer(1, 10))

    # SECTION 6: Explicit NOT FOUND / Audit Gaps Table
    story.append(Paragraph("6. Rigorous Audit: NOT FOUND / Unclear Codebase Items", h1_style))
    story.append(Paragraph("In accordance with strict scientific integrity guidelines, items not explicitly recorded in code or logs are documented below:", body_style))
    
    nf_rows = [
        [Paragraph("Item / Parameter", table_cell_bold), Paragraph("Status", table_cell_bold), Paragraph("Factual Clarification & Evidence from Codebase", table_cell_bold)],
        [Paragraph("Train / Val Image Counts in Logs", table_cell), Paragraph("NOT FOUND", not_found_style), Paragraph("HF dataset streamed at runtime; exact split counts were not saved to disk or log files.", table_cell)],
        [Paragraph("Training Loss / Accuracy Curves", table_cell), Paragraph("NOT FOUND", not_found_style), Paragraph("train.py printed epoch progress to stdout; no CSV, TensorBoard, or JSON log file exists.", table_cell)],
        [Paragraph("Full Confusion Matrix File", table_cell), Paragraph("NOT FOUND", not_found_style), Paragraph("evaluate_metrics.py computed y_true/y_pred, but no confusion matrix plot or matrix was saved.", table_cell)],
        [Paragraph("Dedicated OOD Image Dataset Folder", table_cell), Paragraph("NOT FOUND", not_found_style), Paragraph("No negative/non-plant image folder found on disk. OOD filter relies purely on ImageNet zero-shot.", table_cell)],
        [Paragraph("OOD Threshold Calibration Protocol", table_cell), Paragraph("UNCLEAR", not_found_style), Paragraph("Thresholds 23.0 (energy) and 52.0% (confidence) are hardcoded without calibration documentation.", table_cell)],
        [Paragraph("Specific Training GPU Model Name", table_cell), Paragraph("UNCLEAR", not_found_style), Paragraph("CUDA AMP logic present in train.py, but all recorded benchmark evaluations were executed on CPU.", table_cell)],
        [Paragraph("NUM_EPOCHS Ambiguity", table_cell), Paragraph("CODE DIVERGENCE", not_found_style), Paragraph("consts.py defines NUM_EPOCHS = 7, but an inline comment reads 'Task specific: 3 epochs'.", table_cell)],
        [Paragraph("timm Library Usage", table_cell), Paragraph("NOT INSTALLED", not_found_style), Paragraph("Project relies entirely on torchvision.models.vit_b_16; timm is neither installed nor imported.", table_cell)]
    ]
    t_nf = Table(nf_rows, colWidths=[150, 92, 290])
    t_nf.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#FFF5F5")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#FEB2B2")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_nf)

    # Build PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print("PDF successfully generated at:", pdf_path)

if __name__ == "__main__":
    generate_pdf()
