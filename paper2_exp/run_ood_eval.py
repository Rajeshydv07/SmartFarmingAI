# -*- coding: utf-8 -*-
"""
Paper-2 Read-Only OOD Evaluation Script
Evaluates Vision Transformer (ViT-B/16) and MobileNetV3 Guard for Out-Of-Distribution (OOD) Analysis.
Project root execution: from src.model import get_model, from src.consts import MODEL_DIR
Strictly read-only on existing project files. All outputs saved in paper2_exp/
"""

import os
import sys
import time
import json
import random
import hashlib
import argparse
from datetime import datetime

# Ensure project root is in sys.path so `from src.xxx import yyy` works when running from any cwd
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import MobileNet_V3_Small_Weights
from torchvision.datasets import CIFAR100, DTD, Flowers102
from sklearn.model_selection import train_test_split
from datasets import load_dataset

# Project imports
from src.model import get_model
from src.consts import MODEL_DIR

# Exact plant safelist keywords copied verbatim from src/inference.py (lines 270-283)
PLANT_SAFELIST_KEYWORDS = [
    "cabbage", "broccoli", "cauliflower", "artichoke", "spinach", "lettuce",
    "cucumber", "zucchini", "pumpkin", "squash", "acorn", "butternut",
    "mushroom", "fig", "pineapple", "banana", "strawberry", "orange", "lemon",
    "lime", "apple", "grape", "cherry", "peach", "pear", "mango", "papaya",
    "corn", "maize", "wheat", "rice", "potato", "yam",
    "tomato", "pepper", "chili", "eggplant", "avocado", "coconut",
    "plant", "leaf", "flower", "blossom", "herb", "fern", "moss",
    "tree", "shrub", "vine", "grass", "seed", "root", "stem", "petal",
    "vegetable", "fruit", "crop", "foliage", "daisy", "tulip", "rose",
    "sunflower", "clover", "algae", "seaweed", "bamboo", "cactus", "succulent",
    "kale", "celery", "carrot", "radish", "beet", "turnip", "onion", "garlic",
    "soybean", "bean", "pea", "lentil", "chickpea", "rapeseed", "hay"
]


class TeeLogger:
    """Tee stdout and stderr to both console and a log file."""
    def __init__(self, log_path):
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        self.terminal = sys.stdout
        self.log_file = open(log_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_sha256(filepath):
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


class HFDatasetWrapper(Dataset):
    def __init__(self, hf_ds, indices, prefix, transform):
        self.hf_ds = hf_ds
        self.indices = indices
        self.prefix = prefix
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        item = self.hf_ds[orig_idx]
        img = item["image"].convert("RGB")
        tensor = self.transform(img)
        label = item.get("label", item.get("labels", -1))
        path_or_id = f"{self.prefix}_{orig_idx}"
        return tensor, path_or_id, label, idx


class TorchvisionWrapper(Dataset):
    def __init__(self, tv_ds, indices, prefix, transform):
        self.tv_ds = tv_ds
        self.indices = indices
        self.prefix = prefix
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        img, _ = self.tv_ds[orig_idx]
        img = img.convert("RGB")
        tensor = self.transform(img)
        path_or_id = f"{self.prefix}_{orig_idx}"
        return tensor, path_or_id, -1, idx


class FolderDatasetWrapper(Dataset):
    def __init__(self, file_paths, prefix, transform):
        self.file_paths = file_paths
        self.prefix = prefix
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img)
        path_or_id = os.path.basename(path)
        return tensor, path_or_id, -1, idx


def build_val_transform():
    # Exact preprocessing from src/data_loader.py lines 44-48
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def evaluate_set(
    set_name,
    dataset,
    vit_model,
    mobilenet,
    mb_categories,
    device,
    captured_features,
    out_dir,
    batch_size=32,
    limit=None
):
    meta_path = os.path.join(out_dir, f"{set_name}_meta.csv")
    logits_path = os.path.join(out_dir, f"{set_name}_logits.npy")
    features_path = os.path.join(out_dir, f"{set_name}_features.npy")

    # Resume check: if already completed with exact expected count, skip recomputation
    if os.path.exists(meta_path) and os.path.exists(logits_path) and os.path.exists(features_path):
        try:
            existing_df = pd.read_csv(meta_path)
            if len(existing_df) == len(dataset):
                print(f"[{set_name.upper()}] Found existing complete results ({len(existing_df)} items). Skipping recomputation.")
                return len(existing_df)
            else:
                print(f"[{set_name.upper()}] Existing results have {len(existing_df)} items, expected {len(dataset)}. Recomputing...")
        except Exception as e:
            print(f"[{set_name.upper()}] Could not read existing results ({e}). Recomputing...")

    print(f"\n[{set_name.upper()}] Starting processing ({len(dataset)} total samples)...")
    t0 = time.time()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_logits = []
    all_features = []
    meta_rows = []

    vit_model.eval()
    mobilenet.eval()

    with torch.no_grad():
        for batch_idx, (tensors, path_ids, true_labels, indices) in enumerate(loader):
            tensors = tensors.to(device)
            current_b = tensors.size(0)

            # Clear feature buffer before ViT forward pass
            captured_features.clear()
            vit_out = vit_model(tensors)  # Hook will capture features

            # Feature captured by hook
            if not captured_features:
                raise RuntimeError("ViT forward hook did not capture features! Check model.vit.heads hook.")
            batch_feats = captured_features[-1].cpu().numpy().astype(np.float32)

            batch_logits = vit_out.cpu().numpy().astype(np.float32)
            all_logits.append(batch_logits)
            all_features.append(batch_feats)

            # MobileNet forward pass
            mn_out = mobilenet(tensors)
            mn_prob = torch.softmax(mn_out, dim=-1)
            _, mn_top5_catids = torch.topk(mn_prob, 5, dim=-1)
            mn_top5_cpu = mn_top5_catids.cpu().numpy()

            preds = batch_logits.argmax(axis=1)

            for i in range(current_b):
                pid = path_ids[i]
                t_lbl = int(true_labels[i])
                p_lbl = int(preds[i])

                top5_ids = mn_top5_cpu[i]
                top1_cat = mb_categories[top5_ids[0]].strip()
                top5_cats = [mb_categories[cid].strip() for cid in top5_ids]
                top5_str = "|".join(top5_cats)

                top5_lower = [c.lower() for c in top5_cats]
                whitelist_pass = any(
                    any(k in lbl for k in PLANT_SAFELIST_KEYWORDS)
                    for lbl in top5_lower
                )

                meta_rows.append({
                    "idx": len(meta_rows),
                    "path_or_id": pid,
                    "true_label": t_lbl,
                    "pred_label": p_lbl,
                    "mn_top1": top1_cat,
                    "mn_top5": top5_str,
                    "whitelist_pass": whitelist_pass
                })

            if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(loader):
                processed_so_far = len(meta_rows)
                print(f"  Processed {processed_so_far}/{len(dataset)} ({processed_so_far / (time.time() - t0):.1f} img/s)")

    all_logits_arr = np.concatenate(all_logits, axis=0)
    all_features_arr = np.concatenate(all_features, axis=0)
    meta_df = pd.DataFrame(meta_rows)

    # Save immediately and flush
    meta_path = os.path.join(out_dir, f"{set_name}_meta.csv")
    logits_path = os.path.join(out_dir, f"{set_name}_logits.npy")
    features_path = os.path.join(out_dir, f"{set_name}_features.npy")

    meta_df.to_csv(meta_path, index=False)
    np.save(logits_path, all_logits_arr)
    np.save(features_path, all_features_arr)

    dt = time.time() - t0
    print(f"[{set_name.upper()}] Done! Saved {len(meta_df)} rows to:")
    print(f"  - {meta_path}")
    print(f"  - {logits_path} (shape: {all_logits_arr.shape})")
    print(f"  - {features_path} (shape: {all_features_arr.shape})")
    print(f"  Time taken: {dt:.2f}s ({len(meta_df) / max(dt, 0.001):.1f} img/s)")

    return len(meta_df)


def run_deployed_step(id_eval_dataset, ood_datasets_dict, out_dir, limit=None):
    """
    Step 6: Deployed pipeline evaluation using src.inference.DiseasePredictor
    ENABLE_OOD_FILTER=1
    Subset: 500 random from id_eval + 200 random from each OOD set (seed 42).
    """
    print("\n" + "=" * 60)
    print("STEP 6: Deployed Pipeline Evaluation (--with-deployed)")
    print("=" * 60)

    os.environ["ENABLE_OOD_FILTER"] = "1"
    from src.inference import DiseasePredictor

    predictor = DiseasePredictor()
    # Provide categories locally to avoid network lookup
    if not getattr(predictor, "imagenet_classes", None):
        predictor.imagenet_classes = MobileNet_V3_Small_Weights.IMAGENET1K_V1.meta["categories"]

    temp_img_dir = os.path.join(os.path.dirname(out_dir), "temp_deployed_imgs")
    os.makedirs(temp_img_dir, exist_ok=True)

    rng = np.random.RandomState(42)

    # Determine subset counts
    n_id = 500 if limit is None else min(limit, 500)
    n_id = min(n_id, len(id_eval_dataset))

    expected_total = n_id
    for ood_name, ood_ds in ood_datasets_dict.items():
        n_ood = 200 if limit is None else min(limit, 200)
        expected_total += min(n_ood, len(ood_ds))

    out_csv = os.path.join(out_dir, "deployed_decisions.csv")
    if os.path.exists(out_csv):
        try:
            existing_df = pd.read_csv(out_csv)
            if len(existing_df) == expected_total:
                print(f"[DEPLOYED] Found existing complete deployed decisions ({len(existing_df)} items). Skipping recomputation.")
                return len(existing_df)
            else:
                print(f"[DEPLOYED] Existing decisions have {len(existing_df)} items, expected {expected_total}. Recomputing...")
        except Exception as e:
            print(f"[DEPLOYED] Could not read existing decisions ({e}). Recomputing...")

    decisions = []
    t0 = time.time()

    # 1. id_eval subset
    id_indices = rng.permutation(len(id_eval_dataset))[:n_id]
    print(f"Evaluating {len(id_indices)} samples from id_eval through DiseasePredictor...")

    for i, idx in enumerate(id_indices):
        orig_idx = id_eval_dataset.indices[idx]
        item = id_eval_dataset.hf_ds[orig_idx]
        img = item["image"].convert("RGB")

        temp_path = os.path.join(temp_img_dir, f"temp_id_eval_{i}.jpg")
        img.save(temp_path, "JPEG")

        res = predictor.predict(temp_path)
        if os.path.exists(temp_path):
            os.remove(temp_path)

        decisions.append({
            "set": "id_eval",
            "idx": idx,
            "disease": res.get("disease", ""),
            "confidence": res.get("confidence", 0.0),
            "is_ood": res.get("is_ood", False),
            "energy_score": res.get("energy_score", 0.0),
            "detected_object": res.get("detected_object", ""),
            "view_used": res.get("view_used", "")
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(id_indices):
            print(f"  id_eval: {i + 1}/{len(id_indices)} processed")

    # 2. OOD subsets
    for ood_name, ood_ds in ood_datasets_dict.items():
        n_ood = 200 if limit is None else min(limit, 200)
        n_ood = min(n_ood, len(ood_ds))
        ood_indices = rng.permutation(len(ood_ds))[:n_ood]
        print(f"Evaluating {len(ood_indices)} samples from {ood_name} through DiseasePredictor...")

        for i, idx in enumerate(ood_indices):
            orig_idx = ood_ds.indices[idx]
            # Fetch raw PIL image
            if hasattr(ood_ds, "tv_ds"):
                img, _ = ood_ds.tv_ds[orig_idx]
            elif hasattr(ood_ds, "file_paths"):
                img = Image.open(ood_ds.file_paths[idx])
            else:
                raise ValueError(f"Unknown dataset type for {ood_name}")
            img = img.convert("RGB")

            temp_path = os.path.join(temp_img_dir, f"temp_{ood_name}_{i}.jpg")
            img.save(temp_path, "JPEG")

            res = predictor.predict(temp_path)
            if os.path.exists(temp_path):
                os.remove(temp_path)

            decisions.append({
                "set": ood_name,
                "idx": idx,
                "disease": res.get("disease", ""),
                "confidence": res.get("confidence", 0.0),
                "is_ood": res.get("is_ood", False),
                "energy_score": res.get("energy_score", 0.0),
                "detected_object": res.get("detected_object", ""),
                "view_used": res.get("view_used", "")
            })

            if (i + 1) % 50 == 0 or (i + 1) == len(ood_indices):
                print(f"  {ood_name}: {i + 1}/{len(ood_indices)} processed")

    # Clean up temp dir if empty
    try:
        os.rmdir(temp_img_dir)
    except Exception:
        pass

    deployed_df = pd.DataFrame(decisions)
    out_csv = os.path.join(out_dir, "deployed_decisions.csv")
    deployed_df.to_csv(out_csv, index=False)
    print(f"\nSTEP 6 Completed! Saved {len(deployed_df)} deployed decisions to {out_csv} in {time.time() - t0:.2f}s")
    return len(deployed_df)


def main():
    # Optimize CPU threading for multi-core inference
    num_cpus = os.cpu_count() or 8
    torch.set_num_threads(min(12, num_cpus))
    parser = argparse.ArgumentParser(description="Paper-2 OOD Evaluation Script")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N images of each set for smoke-testing")
    parser.add_argument("--with-deployed", action="store_true", help="Run step 6 deployed pipeline decision evaluation")
    parser.add_argument("--out", type=str, default="paper2_exp/results", help="Output directory for results")
    args = parser.parse_args()

    overall_start_time = time.time()
    set_seed(42)

    # Set up directories and logging
    paper2_exp_dir = os.path.dirname(os.path.abspath(args.out)) if os.path.basename(args.out) == "results" else "paper2_exp"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(paper2_exp_dir, exist_ok=True)

    log_path = os.path.join(paper2_exp_dir, "run_log.txt")
    tee = TeeLogger(log_path)
    sys.stdout = tee
    sys.stderr = tee

    print("=" * 70)
    print("SMARTFARMING AI — PAPER-2 OOD BENCHMARK EVALUATION")
    print(f"Start Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Limit        : {args.limit}")
    print(f"With Deployed: {args.with_deployed}")
    print(f"Output Dir   : {args.out}")
    print("=" * 70)

    # STEP 1: Model load & hooks
    print("\n--- STEP 1: Loading Models & Preparing Feature Extraction ---")
    use_cuda = os.environ.get("USE_CUDA", "0") == "1" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Target Device: {device} (USE_CUDA={os.environ.get('USE_CUDA', '0')}, cuda_avail={torch.cuda.is_available()})")

    class_names_path = os.path.join(MODEL_DIR, "class_names.json")
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes from {class_names_path}")

    vit_model = get_model(num_classes, device)
    weights_path = os.path.join(MODEL_DIR, "best_model.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")
    vit_model.load_state_dict(torch.load(weights_path, map_location=device))
    vit_model.eval()
    print(f"Successfully loaded ViT-B/16 state_dict from {weights_path}")

    weights_size = os.path.getsize(weights_path)
    weights_sha256 = compute_sha256(weights_path)
    print(f"best_model.pth Size: {weights_size} bytes, SHA256: {weights_sha256}")

    # Register forward pre hook on model.vit.heads to capture the 768-d feature
    captured_features = []
    def vit_heads_pre_hook(module, input_tuple):
        # input_tuple[0] is the 768-d token representation before the classification head
        captured_features.append(input_tuple[0].detach().cpu())

    vit_model.vit.heads.register_forward_pre_hook(vit_heads_pre_hook)
    print("Registered forward_pre_hook on model.vit.heads for 768-d representation capture.")

    # Load MobileNetV3 Small for Whitelist Guard
    print("\nLoading MobileNetV3 Small (IMAGENET1K_V1) for Whitelist Guard...")
    mobilenet = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).to(device)
    mobilenet.eval()
    mb_categories = MobileNet_V3_Small_Weights.IMAGENET1K_V1.meta["categories"]
    print(f"Loaded MobileNetV3 with {len(mb_categories)} ImageNet categories.")

    val_transform = build_val_transform()
    print("Prepared validation preprocessing transform (Resize((224,224)) -> ToTensor -> ImageNet Normalize).")

    # STEP 2: PlantVillage splits
    print("\n--- STEP 2: Loading PlantVillage & Creating Stratified Splits ---")
    hf_dataset = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset", "default")
    train_hf = hf_dataset["train"]
    test_hf = hf_dataset["test"]
    print(f"PlantVillage Dataset loaded: {len(train_hf)} train, {len(test_hf)} test samples.")

    # Stratified split: 20% calib (2170), 80% eval (8679), seed 42
    test_indices = np.arange(len(test_hf))
    test_labels = np.array(test_hf["label"])
    calib_indices, eval_indices = train_test_split(
        test_indices,
        test_size=0.80,
        random_state=42,
        stratify=test_labels
    )
    calib_indices = calib_indices.tolist()
    eval_indices = eval_indices.tolist()

    # Train subset: exactly 100 images per class after seed 42 shuffle (3,800 total)
    train_labels = np.array(train_hf["label"])
    train_rng = np.random.RandomState(42)
    train_subset_indices = []
    for c in range(num_classes):
        c_idxs = np.where(train_labels == c)[0]
        c_shuffled = train_rng.permutation(c_idxs)
        train_subset_indices.extend(c_shuffled[:100].tolist())

    print(f"Generated splits: id_calib={len(calib_indices)}, id_eval={len(eval_indices)}, train_subset={len(train_subset_indices)}")

    # Save split indices
    split_indices_dict = {
        "calib": calib_indices,
        "eval": eval_indices,
        "train_subset": train_subset_indices
    }
    split_indices_path = os.path.join(args.out, "split_indices.json")
    with open(split_indices_path, "w", encoding="utf-8") as f:
        json.dump(split_indices_dict, f, indent=2)
    print(f"Saved split indices to {split_indices_path}")

    # Apply CLI limit if requested
    def apply_limit(idxs):
        if args.limit is not None and args.limit > 0:
            return idxs[:args.limit]
        return idxs

    ds_calib = HFDatasetWrapper(test_hf, apply_limit(calib_indices), "hf_test", val_transform)
    ds_eval = HFDatasetWrapper(test_hf, apply_limit(eval_indices), "hf_test", val_transform)
    ds_train_subset = HFDatasetWrapper(train_hf, apply_limit(train_subset_indices), "hf_train", val_transform)

    # STEP 3: OOD Datasets
    print("\n--- STEP 3: Loading OOD Datasets ---")
    ood_rng = np.random.RandomState(42)

    # 1. CIFAR-100 (test)
    cifar100_raw = CIFAR100(root="data", train=False, download=False)
    cifar_idxs = ood_rng.permutation(len(cifar100_raw))[:min(2000, len(cifar100_raw))].tolist()
    ds_cifar100 = TorchvisionWrapper(cifar100_raw, apply_limit(cifar_idxs), "cifar100", val_transform)
    print(f"CIFAR100 (test): selected {len(ds_cifar100)} images (total test set {len(cifar100_raw)})")

    # 2. DTD (test)
    dtd_raw = DTD(root="data", split="test", download=False)
    dtd_idxs = ood_rng.permutation(len(dtd_raw))[:min(2000, len(dtd_raw))].tolist()
    ds_dtd = TorchvisionWrapper(dtd_raw, apply_limit(dtd_idxs), "dtd", val_transform)
    print(f"DTD (test): selected {len(ds_dtd)} images (total test set {len(dtd_raw)})")

    # 3. Flowers102 (test)
    flowers_raw = Flowers102(root="data", split="test", download=False)
    flowers_idxs = ood_rng.permutation(len(flowers_raw))[:min(2000, len(flowers_raw))].tolist()
    ds_flowers102 = TorchvisionWrapper(flowers_raw, apply_limit(flowers_idxs), "flowers102", val_transform)
    print(f"Flowers102 (test): selected {len(ds_flowers102)} images (total test set {len(flowers_raw)})")

    # 4. Manual folders
    manual_folders = {
        "plantdoc": "ood_data/plantdoc",
        "plantseg": "ood_data/plantseg",
        "other_crops": "ood_data/other_crops"
    }
    manual_datasets = {}
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for m_name, m_path in manual_folders.items():
        if os.path.exists(m_path) and os.path.isdir(m_path):
            files = [
                os.path.join(m_path, f) for f in os.listdir(m_path)
                if os.path.splitext(f)[1].lower() in valid_exts
            ]
            if files:
                m_idxs = ood_rng.permutation(len(files))[:min(2000, len(files))].tolist()
                selected_files = [files[i] for i in m_idxs]
                if args.limit is not None and args.limit > 0:
                    selected_files = selected_files[:args.limit]
                manual_datasets[m_name] = FolderDatasetWrapper(selected_files, m_name, val_transform)
                print(f"Loaded manual OOD dataset {m_name}: {len(manual_datasets[m_name])} images")
            else:
                msg = f"SKIPPED: not found (empty folder): {m_path}"
                print(msg)
        else:
            msg = f"SKIPPED: not found: {m_path}"
            print(msg)

    # Order of sets as specified in STEP 5
    all_sets = [
        ("id_calib", ds_calib),
        ("id_eval", ds_eval),
        ("train_subset", ds_train_subset),
        ("cifar100", ds_cifar100),
        ("dtd", ds_dtd),
        ("flowers102", ds_flowers102),
    ]
    for m_name, m_ds in manual_datasets.items():
        all_sets.append((m_name, m_ds))

    # STEP 4 & 5: Evaluate each set & save results
    print("\n--- STEP 4 & 5: Evaluating Sets (Logits, 768-d Features, MobileNet Guard) ---")
    processed_counts = {}

    for set_name, ds in all_sets:
        count = evaluate_set(
            set_name=set_name,
            dataset=ds,
            vit_model=vit_model,
            mobilenet=mobilenet,
            mb_categories=mb_categories,
            device=device,
            captured_features=captured_features,
            out_dir=args.out,
            batch_size=32,
            limit=args.limit
        )
        processed_counts[set_name] = count

    # STEP 6: Deployed pipeline evaluation if requested
    if args.with_deployed:
        ood_dict = {
            "cifar100": ds_cifar100,
            "dtd": ds_dtd,
            "flowers102": ds_flowers102,
        }
        ood_dict.update(manual_datasets)
        deployed_count = run_deployed_step(
            id_eval_dataset=ds_eval,
            ood_datasets_dict=ood_dict,
            out_dir=args.out,
            limit=args.limit
        )
        processed_counts["deployed_decisions"] = deployed_count

    # STEP 7: Generate env_info.txt
    print("\n--- STEP 7: Writing Environment & Run Information ---")
    import sklearn
    env_info_dict = {
        "execution_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": sys.version.replace("\n", " "),
        "torch_version": torch.__version__,
        "torchvision_version": models.__file__.split("site-packages")[0] if hasattr(models, "__file__") else "installed",
        "datasets_version": getattr(load_dataset, "__module__", "datasets"),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "device": str(device),
        "random_seed": 42,
        "best_model_size_bytes": weights_size,
        "best_model_sha256": weights_sha256,
        "image_counts": json.dumps(processed_counts, indent=2),
        "cli_limit": args.limit,
        "with_deployed": args.with_deployed
    }

    # Fetch exact package versions
    try:
        import torchvision
        env_info_dict["torchvision_version"] = torchvision.__version__
    except Exception:
        pass
    try:
        import datasets
        env_info_dict["datasets_version"] = datasets.__version__
    except Exception:
        pass

    env_info_file = os.path.join(paper2_exp_dir, "env_info.txt")
    with open(env_info_file, "w", encoding="utf-8") as f:
        for k, v in env_info_dict.items():
            f.write(f"{k}: {v}\n")
    print(f"Saved environment info to {env_info_file}")

    total_runtime = time.time() - overall_start_time
    print("\n" + "=" * 70)
    print("EVALUATION RUN COMPLETE")
    print(f"Total Runtime: {total_runtime:.2f}s ({total_runtime / 60:.2f} min)")
    print("Images Processed Per Set:")
    for s_name, cnt in processed_counts.items():
        print(f"  - {s_name}: {cnt} images")
    print("Skipped Sets:")
    for m_name, m_path in manual_folders.items():
        if m_name not in manual_datasets:
            print(f"  - {m_name}: SKIPPED (not found at {m_path})")
    print("=" * 70)


if __name__ == "__main__":
    main()
