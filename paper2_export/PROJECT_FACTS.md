# PROJECT_FACTS.md — SmartFarmingAI (Research Paper Export)

> **Generated from code inspection on 2026-10-28.**
> Every fact below is extracted directly from the source files in this project.
> Items that could not be found are marked **NOT FOUND**.

---

## (a) ViT Model Configuration

| Parameter | Value | Source File & Line |
|-----------|-------|-------------------|
| **Library** | `torchvision` (NOT timm) | `model.py` L3: `from torchvision.models import vit_b_16, ViT_B_16_Weights` |
| **Architecture** | ViT-B/16 | `model.py` L7-9 |
| **Pretrained weights** | `ViT_B_16_Weights.DEFAULT` (ImageNet-1K, torchvision hub) | `model.py` L16 |
| **Epochs** | `NUM_EPOCHS = 7` | `consts.py` L12 (comment says "3" but value is `7`) |
| **Base Learning Rate** | `LEARNING_RATE = 2e-5` (encoder unfrozen layers) | `consts.py` L11 |
| **Head Learning Rate** | `1e-3` (classification head) | `train.py` L51 |
| **Batch Size** | `BATCH_SIZE = 8` | `consts.py` L10 |
| **Optimizer** | `AdamW` with differential LR, `weight_decay=0.01` | `train.py` L49-52 |
| **Loss** | `CrossEntropyLoss` | `train.py` L41 |
| **LR Scheduler** | `CosineAnnealingLR(T_max=NUM_EPOCHS)` | `train.py` L55 |
| **Image Size** | `IMAGE_SIZE = 224` | `consts.py` L13 |
| **Gradient Accumulation** | `accumulation_steps = 2` | `train.py` L59 |
| **AMP (Mixed Precision)** | `GradScaler` enabled on CUDA | `train.py` L58 |
| **Frozen layers** | First 6 encoder blocks frozen; last 6 unfrozen | `model.py` L22-28 |
| **Classification head** | `Linear(768→512) → ReLU → Dropout(0.3) → Linear(512→38)` | `model.py` L32-37 |

---

## (b) Checkpoint File

| Detail | Value |
|--------|-------|
| **Checkpoint path** | `saved_models/best_model.pth` |
| **Save method** | `torch.save(model.state_dict(), ...)` — **state_dict only** | 
| **Save condition** | Saved when `val_acc > best_val_acc` (best validation accuracy) |
| **Load method** | `model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))` |
| **Source (save)** | `train.py` L148 |
| **Source (load — inference)** | `inference.py` L68 |
| **Source (load — resume training)** | `train.py` L69 |
| **Also exported as** | `saved_models/best_model.pt` (TorchScript JIT via `export_onnx.py`) |

---

## (c) 38 Class Names (Exact Order from `class_names.json`)

```
 0. Apple___Apple_scab
 1. Apple___Black_rot
 2. Apple___Cedar_apple_rust
 3. Apple___healthy
 4. Blueberry___healthy
 5. Cherry_(including_sour)___Powdery_mildew
 6. Cherry_(including_sour)___healthy
 7. Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
 8. Corn_(maize)___Common_rust_
 9. Corn_(maize)___Northern_Leaf_Blight
10. Corn_(maize)___healthy
11. Grape___Black_rot
12. Grape___Esca_(Black_Measles)
13. Grape___Leaf_blight_(Isariopsis_Leaf_Spot)
14. Grape___healthy
15. Orange___Haunglongbing_(Citrus_greening)
16. Peach___Bacterial_spot
17. Peach___healthy
18. Pepper,_bell___Bacterial_spot
19. Pepper,_bell___healthy
20. Potato___Early_blight
21. Potato___Late_blight
22. Potato___healthy
23. Raspberry___healthy
24. Soybean___healthy
25. Squash___Powdery_mildew
26. Strawberry___Leaf_scorch
27. Strawberry___healthy
28. Tomato___Bacterial_spot
29. Tomato___Early_blight
30. Tomato___Late_blight
31. Tomato___Leaf_Mold
32. Tomato___Septoria_leaf_spot
33. Tomato___Spider_mites Two-spotted_spider_mite
34. Tomato___Target_Spot
35. Tomato___Tomato_Yellow_Leaf_Curl_Virus
36. Tomato___Tomato_mosaic_virus
37. Tomato___healthy
```

---

## (d) Dataset Split

| Detail | Value |
|--------|-------|
| **Dataset** | `BrandonFors/Plant-Diseases-PlantVillage-Dataset` (HuggingFace) |
| **Config** | `"default"` |
| **Split strategy** | Uses HF native `train` / `validation` / `test` splits if available. If no validation split exists: `train_test_split(test_size=0.2)` — **random image-level**, NOT leaf-level |
| **Source** | `data_loader.py` L52-65 |

### Training / Validation Image Counts

> **NOT FOUND** — The code does not log or save the exact train/val/test counts to any file.
> The HuggingFace dataset `BrandonFors/Plant-Diseases-PlantVillage-Dataset` provides pre-made
> splits. Actual counts depend on the dataset version at download time. The code prints
> `len(train_data)` and `len(val_data)` at runtime but does not persist these numbers.

### Evaluation Test Set

| Detail | Value |
|--------|-------|
| **Test set location** | `labeled_test_set/` (35 class subdirectories) |
| **Total test images** | 70 (2 per class × 35 classes) |
| **Source** | Downloaded from HF `test` split by `evaluate_metrics.py` L94-147 |
| **Note** | 35 of 38 classes represented (3 classes missing from test split: `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy` — not in labeled_test_set subdirectories) |

---

## (e) Test Accuracy & Macro F1

| Metric | Value | Source |
|--------|-------|--------|
| **Test Accuracy** | **97.14%** | `eval_results.json` → `classifier.accuracy_pct` |
| **Macro F1** | **0.9695** | `eval_results.json` → `classifier.macro_f1` |
| **Mean Confidence** | 99.28% (std 5.93%) | `eval_results.json` → `classifier.mean_confidence_pct` |
| **Test images** | 70 | `eval_results.json` → `classifier.n_images` |
| **Computation method** | `sklearn.metrics.accuracy_score` + `f1_score(average='macro')` | `evaluate_metrics.py` L217-219 |
| **Misclassified** | 2/70: `Apple___healthy`→`Blueberry___healthy` (100%), `Tomato___Early_blight`→`Tomato___Target_Spot` (50%) | `EVALUATION_RESULTS.md` L64-68 |

### Saved Results Files

| File | Contents |
|------|----------|
| `eval_results.json` | All metrics (classifier, Grad-CAM IoU, retriever, LLM-RAG, latency) |
| `table1_baseline_results.json` | TABLE I — CNN vs ViT vs Hybrid comparison |
| `EVALUATION_RESULTS.md` | Full human-readable evaluation report |
| `eval_gradcam_output.jpg` | Grad-CAM saliency heatmap overlay on test_sample.jpg |
| `benchmark_results.json` | Latency before/after advice cache |

### TABLE I Baseline Comparison (from `table1_baseline_results.json`)

| Model | Accuracy | Macro F1 | Latency (ms/img) |
|-------|----------|----------|-----------------|
| CNN (ResNet-50, zero-shot) | 1.43% | 0.0069 | 35.0 |
| ViT-B/16 (frozen encoder) | 97.14% | 0.9695 | 100.5 |
| ViT-B/16 Hybrid (last-6 unfrozen) | 97.14% | 0.9695 | 98.0 |

---

## (f) OOD Filter (MobileNet-based Non-Plant Rejection)

| Detail | Value | Source |
|--------|-------|--------|
| **MobileNet version** | `MobileNet_V3_Small` | `inference.py` L247 |
| **Weights** | `MobileNet_V3_Small_Weights.IMAGENET1K_V1` | `inference.py` L247 |
| **Feature layer used for classification** | **Full model output (1000-class logits)** — NOT a feature extraction layer. Top-5 class labels are checked against a plant-keyword whitelist | `inference.py` L254-259 |
| **Distance metric** | **NOT cosine/L2/Mahalanobis** — It uses **keyword whitelist matching** on MobileNet's top-5 ImageNet class labels | `inference.py` L269-293 |
| **Threshold mechanism** | Two-layer: (1) MobileNet top-5 labels checked against `plant_safelist_keywords` list. If NO top-5 label contains any plant keyword → `is_non_plant = True`. (2) Energy-based OOD: `energy_score > 23.0` OR `highest_conf < 52.0` → `is_ood = True` | `inference.py` L292-299 |
| **Energy score formula** | `-T * logsumexp(logits/T)` with `T=1.0` | `inference.py` L216 |
| **Energy threshold** | `23.0` | `inference.py` L299 |
| **Confidence threshold** | `52.0%` (below this → OOD) | `inference.py` L299 |
| **Enable flag** | Off by default; enabled by env var `ENABLE_OOD_FILTER=1` | `inference.py` L239 |
| **ImageNet class labels** | Downloaded at runtime from `https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt` | `inference.py` L251-252 |

### Plant Safelist Keywords (82 keywords)

```
cabbage, broccoli, cauliflower, artichoke, spinach, lettuce, cucumber, zucchini,
pumpkin, squash, acorn, butternut, mushroom, fig, pineapple, banana, strawberry,
orange, lemon, lime, apple, grape, cherry, peach, pear, mango, papaya, corn, maize,
wheat, rice, potato, yam, tomato, pepper, chili, eggplant, avocado, coconut, plant,
leaf, flower, blossom, herb, fern, moss, tree, shrub, vine, grass, seed, root, stem,
petal, vegetable, fruit, crop, foliage, daisy, tulip, rose, sunflower, clover, algae,
seaweed, bamboo, cactus, succulent, kale, celery, carrot, radish, beet, turnip, onion,
garlic, soybean, bean, pea, lentil, chickpea, rapeseed, hay
```

---

## (g) OOD Non-Plant Images Used

> **NOT FOUND** — No dedicated non-plant/OOD image folder or dataset exists in this project.
> The OOD filter works at inference time by using the pretrained MobileNet_V3_Small on
> ImageNet labels — it does NOT require a separate non-plant training set.
> No threshold calibration dataset was found.
> The energy threshold `23.0` and confidence threshold `52.0` appear hardcoded in
> `inference.py` L299; no code or log shows how/when these values were empirically set.

---

## (h) Environment

| Detail | Value |
|--------|-------|
| **Python** | 3.13.2 (MSC v.1942 64 bit AMD64) |
| **PyTorch** | 2.6.0+cu124 |
| **torchvision** | 0.21.0+cu124 |
| **numpy** | 2.4.4 |
| **Pillow** | 12.2.0 |
| **scikit-learn** | 1.8.0 |
| **tqdm** | 4.67.3 |
| **timm** | NOT INSTALLED |
| **DEVICE used for eval** | CPU (`eval_results.json` → `meta.device`) |
| **CUDA available in env** | Yes (torch+cu124 installed), but `DEVICE` defaults to CPU unless `USE_CUDA=1` env var is set (`consts.py` L18) |
| **OS** | Windows (64-bit) |

---

## Preprocessing / Transforms Summary

### Training Augmentations (`data_loader.py` L32-42)

```python
transforms.RandomResizedCrop(224, scale=(0.7, 1.0))
transforms.RandomHorizontalFlip()
transforms.RandomVerticalFlip()
transforms.RandomRotation(30)
transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5)
transforms.RandomAutocontrast(p=0.5)
transforms.ToTensor()
transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

### Validation / Eval Transform (`data_loader.py` L44-48)

```python
transforms.Resize((224, 224))
transforms.ToTensor()
transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

### Inference Transform (`inference.py` L83-88)

```python
transforms.Resize(256)            # Resize smaller edge to 256
transforms.CenterCrop(224)        # Take 224×224 center
transforms.ToTensor()
transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

### Inference TTA (Test-Time Augmentation) Voting (`inference.py` L139-192)

Multi-view inference with **max-confidence voting** across:
- **Standard**: Resize(224,224) direct
- **Center-Zoom**: Resize(256) → CenterCrop(224)
- **Deep-Center-Zoom**: Resize(450) → CenterCrop(224)
- **Macro-Center-Zoom**: Resize(650) → CenterCrop(224)
- **FiveCrop**: Resize(500) → FiveCrop(224) → 5 patches (TL, TR, BL, BR, Center)

Total: up to **9 views** (4 zoom levels + 5 crops); highest-confidence prediction wins.
In cloud mode (`LOW_MEMORY_MODE`): reduced to **2 views** only (Standard + Center-Zoom).

---

## Grad-CAM Implementation (`visualize.py`)

| Detail | Value |
|--------|-------|
| **Method** | Input-gradient saliency (∂score/∂input_pixels), NOT standard Grad-CAM encoder hooks |
| **Reason** | Standard Grad-CAM produces zero heatmaps on ViT due to activation-gradient collapse after ReLU |
| **Output resolution** | 14×14 patch grid (matches ViT patch tokens) |
| **Normalization** | ReLU + min-max normalize to [0, 1] |
| **Cloud fallback** | Forward-only pixel variance + channel difference heuristic (no backprop) |
| **Overlay** | JET colormap, alpha=0.55 blending on 224×224 resized original |

---

## Files in This Export

| File | Description |
|------|-------------|
| `model.py` | ViT-B/16 model definition (`PlantDiseaseModel` class) |
| `train.py` | Training script (AdamW, CosineAnnealing, AMP, checkpoint save) |
| `inference.py` | Full inference pipeline (multi-view TTA, OOD filter, Grad-CAM) |
| `data_loader.py` | HuggingFace dataset loader + augmentation transforms |
| `consts.py` | All hyperparameters (batch size, LR, epochs, image size, device) |
| `visualize.py` | Grad-CAM / input-gradient saliency + heatmap overlay |
| `retrain.py` | Community contribution retraining pipeline |
| `export_onnx.py` | TorchScript (JIT) export script |
| `evaluate_metrics.py` | Full evaluation script (accuracy, F1, Grad-CAM IoU, retriever, latency) |
| `run_baseline_comparison.py` | TABLE I: CNN vs ViT vs Hybrid comparison |
| `requirements.txt` | Project dependencies |
| `class_names.json` | 38 class names in order |
| `eval_results.json` | Saved evaluation metrics (JSON) |
| `table1_baseline_results.json` | TABLE I results (JSON) |
| `benchmark_results.json` | Latency benchmark (before/after cache) |
| `EVALUATION_RESULTS.md` | Full evaluation report (human-readable) |
| `SmartFarmingAI_Research_Paper_Data_Report.pdf` | **Compiled Master PDF Report covering all Comment 1 & Comment 2 questions** |
| `generate_paper_report_pdf.py` | Standalone script to reproduce the master PDF |

---

## Saved Artifacts / Results File Paths (in original project)

| File | Path |
|------|------|
| Model weights (state_dict) | `saved_models/best_model.pth` |
| TorchScript model | `saved_models/best_model.pt` |
| Quantized model | `saved_models/best_model_int8.pt` |
| Class names | `saved_models/class_names.json` |
| Eval results JSON | `eval_results.json` |
| TABLE I results JSON | `table1_baseline_results.json` |
| Benchmark latency JSON | `benchmark_results.json` |
| Evaluation report | `EVALUATION_RESULTS.md` |
| Grad-CAM output | `eval_gradcam_output.jpg` |
| Heatmap examples | `heatmap_*.jpg` / `heatmap_*.webp` (root directory) |
| Bounding box annotations | `annotated_boxes.json` |
| RAG chunks | `saved_models/rag_chunks.json` |
| Advice cache | `saved_models/advice_cache.json` |
| Labeled test set | `labeled_test_set/<ClassName>/*.jpg` (70 images, 35 classes) |

### Training Logs / Curves

> **NOT FOUND** — Training loss/accuracy curves are NOT saved to any file.
> `train.py` prints epoch-wise metrics to stdout but does NOT persist them to
> a log file, CSV, or TensorBoard. No training history JSON exists.

### Confusion Matrix

> **NOT FOUND** — No confusion matrix is computed or saved anywhere in the codebase.
> `evaluate_metrics.py` computes `y_true` and `y_pred` arrays (sklearn) but does
> not generate or save a confusion matrix.

---

## NOT FOUND / UNCLEAR Items Summary

| # | Item | Status |
|---|------|--------|
| 1 | **Train/Val image counts** | NOT FOUND — HF dataset loaded at runtime, counts not persisted |
| 2 | **Training logs / loss curves** | NOT FOUND — stdout only, no file logging |
| 3 | **Confusion matrix** | NOT FOUND — not computed or saved |
| 4 | **OOD non-plant image folder** | NOT FOUND — no dedicated non-plant dataset; MobileNet uses ImageNet pretrained labels at runtime |
| 5 | **OOD threshold calibration** | UNCLEAR — energy threshold `23.0` and confidence threshold `52.0` are hardcoded; no code shows how these values were determined or on what data |
| 6 | **GPU used for training** | UNCLEAR — code supports CUDA but `USE_CUDA=1` env var must be set; eval was run on CPU. Training GPU name not logged to any file |
| 7 | **Epoch-level best val accuracy during training** | NOT FOUND — only final `best_model.pth` saved; no training history file |
| 8 | **`consts.py` NUM_EPOCHS comment mismatch** | Comment says "3 epochs as requested" but value is `7` — actual training epochs unclear |
| 9 | **timm library** | NOT INSTALLED — project uses `torchvision.models.vit_b_16` exclusively |
| 10 | **Per-class test predictions (full list)** | NOT FOUND — `evaluate_metrics.py` shows errors to stdout but does not save per-image prediction CSV |

---

## (i) PlantVillage Dataset — Path, Structure, Image Counts

### Source

- **HuggingFace ID:** `BrandonFors/Plant-Diseases-PlantVillage-Dataset`
- **Config:** `"default"`, Builder: `parquet`
- **Loaded in code:** `data_loader.py` L52 → `load_dataset(HF_DATASET_NAME, "default")`

### Local Cache Path

```
C:\Users\RISHAV\.cache\huggingface\datasets\BrandonFors___plant-diseases-plant_village-dataset\
  └── default\0.0.0\96bdc27bd804297b76f373cba1c935e52076e107\
        ├── dataset_info.json
        ├── plant-diseases-plant_village-dataset-train-00000-of-00002.arrow   (477.28 MB)
        ├── plant-diseases-plant_village-dataset-train-00001-of-00002.arrow   (175.44 MB)
        └── plant-diseases-plant_village-dataset-test.arrow                   (162.48 MB)
```

> Dataset is stored as Apache Arrow files (Parquet-backed), NOT as image folders.
> Each row contains an `image` (PIL Image) and a `label` (ClassLabel int 0–37).

### Split Sizes (from `dataset_info.json`)

| Split | Images | Bytes |
|-------|--------|-------|
| **train** | **43,456** | 684,282,915 |
| **test** | **10,849** | 170,338,962 |
| **validation** | *(not present natively)* | — |
| **Total** | **54,305** | 854,621,877 |

> No native `validation` split exists. `data_loader.py` L59–60 handles this:
> `split = dataset[train_split].train_test_split(test_size=0.2)`
> So effective training split is **~34,765 train** / **~8,691 val** (random image-level, 80/20).

### Labeled Test Set (on-disk evaluation subset)

```
labeled_test_set/
  ├── Apple___Apple_scab/          (2 images: test_000.jpg, test_001.jpg)
  ├── Apple___Black_rot/           (2 images)
  ├── ...
  └── Tomato___Target_Spot/        (2 images)
```

- **Path:** `labeled_test_set/` (project root)
- **35 class folders**, 2 images each = **70 images total**
- **Image naming:** `test_000.jpg`, `test_001.jpg`
- **Source:** Downloaded from HF `test` split by `evaluate_metrics.py` L94–147
- **3 classes missing:** `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy`

---

## (j) 38 Class Folder Names — Exact Spelling (as in `dataset_info.json` and `class_names.json`)

```
 0. Apple___Apple_scab
 1. Apple___Black_rot
 2. Apple___Cedar_apple_rust
 3. Apple___healthy
 4. Blueberry___healthy
 5. Cherry_(including_sour)___Powdery_mildew
 6. Cherry_(including_sour)___healthy
 7. Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
 8. Corn_(maize)___Common_rust_
 9. Corn_(maize)___Northern_Leaf_Blight
10. Corn_(maize)___healthy
11. Grape___Black_rot
12. Grape___Esca_(Black_Measles)
13. Grape___Leaf_blight_(Isariopsis_Leaf_Spot)
14. Grape___healthy
15. Orange___Haunglongbing_(Citrus_greening)
16. Peach___Bacterial_spot
17. Peach___healthy
18. Pepper,_bell___Bacterial_spot
19. Pepper,_bell___healthy
20. Potato___Early_blight
21. Potato___Late_blight
22. Potato___healthy
23. Raspberry___healthy
24. Soybean___healthy
25. Squash___Powdery_mildew
26. Strawberry___Leaf_scorch
27. Strawberry___healthy
28. Tomato___Bacterial_spot
29. Tomato___Early_blight
30. Tomato___Late_blight
31. Tomato___Leaf_Mold
32. Tomato___Septoria_leaf_spot
33. Tomato___Spider_mites Two-spotted_spider_mite
34. Tomato___Target_Spot
35. Tomato___Tomato_Yellow_Leaf_Curl_Virus
36. Tomato___Tomato_mosaic_virus
37. Tomato___healthy
```

> **Spelling notes:**
> - `Haunglongbing` (index 15) — this is the dataset's spelling; the standard spelling is *Huanglongbing*
> - `Common_rust_` (index 8) — trailing underscore is in the dataset
> - `Cercospora_leaf_spot Gray_leaf_spot` (index 7) — space, NOT underscore, before "Gray"
> - `Spider_mites Two-spotted_spider_mite` (index 33) — space before "Two", hyphen in "Two-spotted"
> - `Pepper,_bell` (indices 18–19) — comma after "Pepper"
> - These names match exactly in `class_names.json`, `dataset_info.json`, and `labeled_test_set/` folder names.

---

## (k) One-Line Inference Example

**Minimal code to load an image and get a prediction** (from `inference.py`):

```python
from src.inference import DiseasePredictor

predictor = DiseasePredictor()                               # loads ViT-B/16 + saved_models/best_model.pth
result    = predictor.predict("path/to/leaf.jpg")            # returns dict with disease, confidence, top3, is_ood
print(result["disease"], result["confidence"])                # e.g.  "Tomato___Late_blight"  92.37
```

**What happens under the hood (single-line trace):**

```
Image.open(path) → EXIF-fix → RGB → [up to 9 TTA views: Resize/CenterCrop/FiveCrop → Normalize(ImageNet)] →
model(tensor) per view → softmax → max-confidence view wins → energy OOD check → result dict
```

**Even more minimal (raw PyTorch, no wrapper):**

```python
import torch, json
from PIL import Image
from torchvision import transforms
from src.model import get_model

class_names = json.load(open("saved_models/class_names.json"))
model = get_model(len(class_names), "cpu")
model.load_state_dict(torch.load("saved_models/best_model.pth", map_location="cpu"))
model.eval()

img = Image.open("leaf.jpg").convert("RGB")
tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])(img).unsqueeze(0)

with torch.no_grad():
    pred = class_names[torch.argmax(model(tensor)).item()]
print(pred)   # → "Apple___Apple_scab"
```
