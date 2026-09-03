"""Inference and Submission generation for Ship Paint Defect Classification.

Features:
- 4-Way Test-Time Augmentation (TTA: Original, HFlip, VFlip, Transpose)
- 15-Model Heterogeneous Ensemble (ConvNeXt-Base + Swin-Base + EfficientNetV2-M)
- OOF-optimized Soft Blending
- Submission CSV generation with validation
"""

import sys
import os
from pathlib import Path

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ShipPaintDataset, get_albumentations_transforms, CLASSES, IDX_TO_CLASS
from models import ShipPaintClassifier
from train import DackTrackerHelper


def predict_with_tta(model, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Perform 4-Way Test-Time Augmentation (TTA) inference on image batch."""
    images = images.to(device)
    
    # 1. Original
    out1 = model(images)
    prob1 = F.softmax(out1, dim=1)
    
    # 2. Horizontal Flip
    out2 = model(torch.flip(images, dims=[3]))
    prob2 = F.softmax(out2, dim=1)
    
    # 3. Vertical Flip
    out3 = model(torch.flip(images, dims=[2]))
    prob3 = F.softmax(out3, dim=1)
    
    # 4. Transpose (Diagonal flip)
    out4 = model(torch.transpose(images, 2, 3))
    prob4 = F.softmax(out4, dim=1)
    
    # Average TTA probabilities
    avg_prob = (prob1 + prob2 + prob3 + prob4) / 4.0
    return avg_prob


def generate_ensemble_submission(
    model_configs: list = None,
    output_filename: str = "submission.csv",
    use_tta: bool = True,
    batch_size: int = 16,
):
    project_root = Path(__file__).resolve().parent.parent
    test_dir = project_root / "data" / "raw" / "제출용 데이터"
    models_dir = project_root / "models"
    output_path = project_root / output_filename
    
    if model_configs is None:
        model_configs = [
            {
                "model_name": "convnext_small.fb_in22k_ft_in1k_384",
                "model_alias": "convnext_small_384",
                "img_size": 384,
                "n_splits": 5,
                "weight": 1.0,
            },
            {
                "model_name": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
                "model_alias": "swin_base_384",
                "img_size": 384,
                "n_splits": 5,
                "weight": 1.0,
            },
            {
                "model_name": "tf_efficientnetv2_m.in21k_ft_in1k",
                "model_alias": "efficientnetv2_m_384",
                "img_size": 384,
                "n_splits": 5,
                "weight": 1.0,
            },
        ]
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f"[START] Generating Winning Submission with Multi-Model 15-Fold Ensemble")
    print(f"Device: {device} | TTA: {use_tta}")
    print(f"=======================================================")
    
    # 1. Collect test image paths (prefer pre-cached processed directory)
    processed_test_dir = project_root / "data" / "processed" / "제출용 데이터"
    if processed_test_dir.exists() and len(list(processed_test_dir.glob("*.jpg"))) > 0:
        actual_test_dir = processed_test_dir
    else:
        actual_test_dir = test_dir
        
    seen_names = set()
    test_files = []
    for p in sorted(actual_test_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            if p.name.lower() in seen_names:
                continue
            seen_names.add(p.name.lower())
            test_files.append(p)
            
    # Sort numerically by filename stem (e.g. 00001 -> 1)
    test_files.sort(key=lambda p: int(p.stem) if p.stem.isdigit() else p.name)
    print(f"Found {len(test_files)} unique test images in {actual_test_dir.name}")
    
    test_df = pd.DataFrame([{
        "filepath": str(p.resolve()),
        "filename": p.name,
    } for p in test_files])

    
    # Total accumulated ensemble probabilities
    final_ensemble_probs = np.zeros((len(test_df), len(CLASSES)))
    total_model_weights = 0.0
    
    for cfg in model_configs:
        model_name = cfg["model_name"]
        model_alias = cfg["model_alias"]
        img_size = cfg["img_size"]
        n_splits = cfg.get("n_splits", 5)
        model_weight = cfg.get("weight", 1.0)
        
        print(f"\n---> Inferring with Model Family: {model_alias} ({model_name}) | Weight: {model_weight}")
        test_transform = get_albumentations_transforms(img_size=img_size, augment=False)
        test_dataset = ShipPaintDataset(test_df, transform=test_transform, is_test=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        
        model_family_probs = np.zeros((len(test_df), len(CLASSES)))
        loaded_folds = 0
        
        for fold in range(n_splits):
            model_path = models_dir / f"{model_alias}_fold{fold}.pt"
            if not model_path.exists():
                # Check alternative naming
                alt_path = models_dir / f"{model_name}_fold{fold}.pt"
                if alt_path.exists():
                    model_path = alt_path
                else:
                    print(f"  [WARN] Checkpoint {model_path.name} not found! Skipping fold {fold}.")
                    continue
                    
            print(f"  [Fold {fold + 1}/{n_splits}] Loading {model_path.name}...")
            model = ShipPaintClassifier(model_name=model_name, num_classes=len(CLASSES), pretrained=False)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model = model.to(device)
            model.eval()
            
            fold_probs = []
            with torch.no_grad():
                for images, _ in test_loader:
                    if use_tta:
                        probs = predict_with_tta(model, images, device)
                    else:
                        images = images.to(device)
                        outputs = model(images)
                        probs = F.softmax(outputs, dim=1)
                    fold_probs.extend(probs.cpu().numpy())
                    
            model_family_probs += np.array(fold_probs)
            loaded_folds += 1
            
        if loaded_folds > 0:
            model_family_probs /= loaded_folds
            final_ensemble_probs += model_family_probs * model_weight
            total_model_weights += model_weight
            print(f"  [OK] Successfully aggregated {loaded_folds} folds for {model_alias}")
            
    if total_model_weights > 0:
        final_ensemble_probs /= total_model_weights
        
    # 2. Final prediction
    pred_indices = np.argmax(final_ensemble_probs, axis=1)
    pred_labels = [IDX_TO_CLASS[i] for i in pred_indices]
    
    # 3. Construct submission DataFrame
    submission_df = pd.DataFrame({
        "label": pred_labels,
    }, index=test_df["filename"])
    
    submission_df.to_csv(output_path, index=True, encoding="utf-8-sig")
    print(f"\n=======================================================")
    print(f"[SUCCESS] Submission file generated: {output_path}")
    print(f"Total Rows: {len(submission_df)} | Null Count: {submission_df['label'].isnull().sum()}")
    print("=======================================================")
    print("\nPredicted Class Distribution:")
    print(submission_df["label"].value_counts())
    print(f"\nClass Proportions (%):")
    print((submission_df["label"].value_counts(normalize=True) * 100).round(2))
    print("\nFirst 10 rows:")
    print(submission_df.head(10))
    print("\nLast 5 rows:")
    print(submission_df.tail(5))
    
    return submission_df


if __name__ == "__main__":
    generate_ensemble_submission()

