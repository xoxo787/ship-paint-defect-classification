"""Dataset and DataLoader utilities for Ship Paint Defect Classification.

Features:
- Aspect-Ratio Preserving padding (LongestMaxSize + PadIfNeeded)
- Robust texture-centric domain augmentations (Albumentations 2.x)
- Stratified 5-Fold splitting preserving class balance
"""

import unicodedata
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Class definitions (Canonical 5 classes)
CLASSES = ["양품", "도막떨어짐", "스크래치", "부풀음", "이물질포함"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

def normalize_str(s: str) -> str:
    """Normalize unicode strings to NFC for consistent matching."""
    return unicodedata.normalize("NFC", s)


def load_dataset_metadata(data_dir: Path = None) -> pd.DataFrame:
    """Scan dataset directory (preferring pre-cached data/processed) and build DataFrame."""

    project_root = Path(__file__).resolve().parent.parent
    if data_dir is None:
        processed_dir = project_root / "data" / "processed"
        if processed_dir.exists() and len(list(processed_dir.glob("*/*"))) > 0:
            data_dir = processed_dir
        else:
            data_dir = project_root / "data" / "raw"
            
    records = []
    for sub_dir in data_dir.iterdir():
        if not sub_dir.is_dir():
            continue
        
        dir_name = normalize_str(sub_dir.name)
        
        if "제출용" in dir_name or "submission" in dir_name.lower():
            continue
        
        # Determine label based on folder name
        if "도막떨어짐" in dir_name:
            label = "도막떨어짐"
        elif "스크래치" in dir_name:
            label = "스크래치"
        elif "부풀음" in dir_name:
            label = "부풀음"
        elif "이물질포함" in dir_name:
            label = "이물질포함"
        elif "양품" in dir_name:
            label = "양품"
        else:
            continue

        
        seen_files = set()
        for img_path in sorted(sub_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                resolved = str(img_path.resolve())
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                records.append({
                    "filepath": resolved,
                    "filename": img_path.name,
                    "label": label,
                    "label_idx": CLASS_TO_IDX[label],
                    "source_folder": sub_dir.name,
                })
            
    df = pd.DataFrame(records)
    return df


def create_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Create Stratified K-Fold splits ensuring identical class distribution across folds."""
    df = df.copy().reset_index(drop=True)
    df["fold"] = -1
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    for fold, (_, val_idx) in enumerate(skf.split(df, df["label_idx"])):
        df.loc[val_idx, "fold"] = fold
        
    return df


def get_albumentations_transforms(img_size: int = 384, augment: bool = True):
    """Build Albumentations transform pipeline preserving aspect-ratio."""
    if augment:
        return A.Compose([
            A.LongestMaxSize(max_size=img_size, interpolation=cv2.INTER_CUBIC),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_REFLECT,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.08, 0.08),
                rotate=(-30, 30),
                border_mode=cv2.BORDER_REFLECT,
                p=0.5,
            ),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.08, p=0.5),
            A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
            A.GaussNoise(p=0.3),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(16, 36),
                hole_width_range=(16, 36),
                fill=0,
                p=0.3,
            ),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.LongestMaxSize(max_size=img_size, interpolation=cv2.INTER_CUBIC),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_REFLECT,
            ),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


def get_transforms(img_size: int = 384, augment: bool = True):
    """Compatibility wrapper for get_albumentations_transforms."""
    return get_albumentations_transforms(img_size=img_size, augment=augment)


class ShipPaintDataset(Dataset):
    """PyTorch Dataset for Ship Paint Defect Images with Albumentations pipeline."""

    def __init__(self, df: pd.DataFrame, transform=None, is_test: bool = False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, any]:
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        
        # Read image cleanly with PIL (handles Windows unicode paths natively)
        with Image.open(img_path) as pil_img:
            image = np.array(pil_img.convert("RGB"))
            
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
            
        if self.is_test:
            return image, row["filename"]
        else:
            label_idx = torch.tensor(row["label_idx"], dtype=torch.long)
            return image, label_idx


