"""Stratified 5-Fold Training Pipeline with Focal Loss, AMP, and OOF Matrix Export."""

import os
import sys
import json
import time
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report
from tqdm import tqdm
import httpx

from dataset import load_dataset_metadata, create_folds, ShipPaintDataset, get_albumentations_transforms, CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
from models import ShipPaintClassifier


class SmoothFocalLoss(nn.Module):
    """Focal Loss with Label Smoothing for imbalanced and hard defect classification."""

    def __init__(self, gamma: float = 1.5, smoothing: float = 0.05, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(-1)
        # Create smoothed targets
        with torch.no_grad():
            smooth_targets = torch.full_like(logits, self.smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # Focal modulation: (1 - p_t)^gamma
        pt = (probs * smooth_targets).sum(dim=-1, keepdim=True)
        focal_weight = torch.pow(1.0 - pt + 1e-6, self.gamma)
        
        loss = - (focal_weight * smooth_targets * log_probs).sum(dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class DackTrackerHelper:
    """Client for logging experiments and runs to DACK REST API."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765"):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(base_url=self.base_url, timeout=30.0)

    def is_available(self) -> bool:
        try:
            r = self.client.get("/api/health")
            return r.status_code == 200
        except Exception:
            return False

    def create_experiment(self, title: str, hypothesis: str, tags: list = None, priority: str = "high"):
        payload = {
            "title": title,
            "hypothesis": hypothesis,
            "tags": tags or [],
            "priority": priority,
            "owner": "ml-engineer",
        }
        r = self.client.post("/api/experiments", json=payload)
        r.raise_for_status()
        return r.json()

    def start_run(self, experiment_id: str, model_type: str, parameters: dict, validation: dict, metric: dict, data_version: str, feature_set: str, seed: int = 42):
        payload = {
            "experiment_id": experiment_id,
            "model_type": model_type,
            "parameters": parameters,
            "validation": validation,
            "metric": metric,
            "data_version": data_version,
            "feature_set": feature_set,
            "random_seed": seed,
        }
        r = self.client.post("/api/runs/start", json=payload)
        r.raise_for_status()
        return r.json()

    def complete_run(self, run_id: str, fold_scores: list, oof_metric: float, insights: str = "", artifact_paths: list = None):
        payload = {
            "fold_scores": fold_scores,
            "oof_metric": oof_metric,
            "insights": insights,
            "artifact_paths": artifact_paths or [],
        }
        r = self.client.post(f"/api/runs/{run_id}/complete", json=payload)
        r.raise_for_status()
        return r.json()

    def log_submission(self, run_id: str, competition: str, submission_file: str, public_lb: float, risk_level: str = "low", risk_basis: str = ""):
        payload = {
            "run_id": run_id,
            "competition": competition,
            "submission_file": submission_file,
            "public_lb": public_lb,
            "generalization_risk_level": risk_level,
            "generalization_risk_basis": risk_basis,
        }
        r = self.client.post("/api/submissions", json=payload)
        r.raise_for_status()
        return r.json()


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []
    
    for images, targets in dataloader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        
        with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
            
        if scaler is not None and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())
        
    epoch_loss = total_loss / len(dataloader.dataset)
    epoch_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return epoch_loss, epoch_f1


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []
    
    with torch.no_grad():
        for images, targets in dataloader:
            images, targets = images.to(device), targets.to(device)
            with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            
            total_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())
            
    val_loss = total_loss / len(dataloader.dataset)
    val_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    val_acc = accuracy_score(all_targets, all_preds)
    return val_loss, val_f1, val_acc, np.array(all_probs), np.array(all_preds), np.array(all_targets)


def run_training_experiment(
    model_name: str = "convnext_small.fb_in22k_ft_in1k_384",
    model_alias: str = None,
    img_size: int = 384,
    batch_size: int = 16,
    epochs: int = 10,
    lr_head: float = 5e-4,
    lr_backbone: float = 5e-5,
    n_splits: int = 5,
    seed: int = 42,
    exp_title: str = None,
    exp_hypothesis: str = None,
    tags: list = None,
):
    if model_alias is None:
        model_alias = model_name.split(".")[0].replace("/", "_")
        
    project_root = Path(__file__).resolve().parent.parent
    raw_data_dir = project_root / "data" / "raw"
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    
    print(f"\n=======================================================")
    print(f"[START] 5-Fold Training: {model_alias} ({model_name}) on {device}")
    print(f"Image Size: {img_size}x{img_size} | Epochs: {epochs} | Batch Size: {batch_size}")
    print(f"=======================================================")
    
    # 1. Load Data Metadata
    df = load_dataset_metadata(raw_data_dir)
    print(f"Total training samples: {len(df)}")
    print("Class distribution:")
    print(df["label"].value_counts())
    
    df_folds = create_folds(df, n_splits=n_splits, seed=seed)
    
    # 2. DACK Tracker Initialization
    dack = DackTrackerHelper("http://127.0.0.1:8765")
    dack_exp = None
    dack_run = None
    
    if dack.is_available():
        print("\n[DACK] Connecting to DACK Kanban Tracker...")
        title = exp_title or f"{model_alias} Stratified 5-Fold Training ({img_size}x{img_size})"
        hypo = exp_hypothesis or f"{model_name} 사전학습 백본과 Focal Loss, 도장 특화 증강으로 높은 Macro F1 달성"
        dack_exp = dack.create_experiment(
            title=title,
            hypothesis=hypo,
            tags=tags or ["ensemble-candidate", model_alias, "5-fold"],
            priority="high",
        )
        print(f"Registered DACK Experiment: [{dack_exp['display_id']}] {dack_exp['title']}")
        
        dack_run = dack.start_run(
            experiment_id=dack_exp["id"],
            model_type=model_name,
            parameters={
                "img_size": img_size,
                "batch_size": batch_size,
                "epochs": epochs,
                "lr_head": lr_head,
                "lr_backbone": lr_backbone,
                "optimizer": "AdamW",
                "loss": "SmoothFocalLoss",
            },
            validation={
                "strategy": "StratifiedKFold",
                "n_splits": n_splits,
                "seed": seed,
            },
            metric={"name": "macro_f1", "direction": "maximize"},
            data_version="raw_v1",
            feature_set=f"aspect_pad_{img_size}x{img_size}",
            seed=seed,
        )
        print(f"Started DACK Run: {dack_run['id']}")

    # 3. 5-Fold Cross Validation Loop
    fold_f1_scores = []
    oof_predictions = np.zeros((len(df_folds), len(CLASSES)))
    saved_model_paths = []
    
    train_transforms = get_albumentations_transforms(img_size=img_size, augment=True)
    val_transforms = get_albumentations_transforms(img_size=img_size, augment=False)
    
    for fold in range(n_splits):
        print(f"\n--- [{model_alias}] Fold {fold + 1}/{n_splits} ---")
        train_df = df_folds[df_folds["fold"] != fold].reset_index(drop=True)
        val_df = df_folds[df_folds["fold"] == fold].reset_index(drop=True)
        val_indices = df_folds[df_folds["fold"] == fold].index
        
        train_dataset = ShipPaintDataset(train_df, transform=train_transforms)
        val_dataset = ShipPaintDataset(val_df, transform=val_transforms)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        
        model = ShipPaintClassifier(model_name=model_name, num_classes=len(CLASSES), pretrained=True, drop_rate=0.3)
        model = model.to(device)
        
        criterion = SmoothFocalLoss(gamma=1.5, smoothing=0.05)
        param_groups = model.get_parameter_groups(lr_backbone=lr_backbone, lr_head=lr_head, weight_decay=1e-2)
        optimizer = torch.optim.AdamW(param_groups)
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        
        best_val_f1 = 0.0
        best_val_probs = None
        best_model_path = models_dir / f"{model_alias}_fold{fold}.pt"
        
        for epoch in range(1, epochs + 1):
            train_loss, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
            val_loss, val_f1, val_acc, val_probs, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step()
            
            print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {train_loss:.4f} F1: {train_f1:.4f} | Val Loss: {val_loss:.4f} F1: {val_f1:.4f} Acc: {val_acc:.4f}")
            
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_val_probs = val_probs
                torch.save(model.state_dict(), best_model_path)
                
        print(f"[{model_alias}] Fold {fold + 1} Best Macro F1: {best_val_f1:.4f}")
        fold_f1_scores.append(best_val_f1)
        oof_predictions[val_indices] = best_val_probs
        saved_model_paths.append(str(best_model_path.relative_to(project_root)).replace("\\", "/"))

    # 4. Out-of-Fold (OOF) Evaluation & Export
    oof_preds = np.argmax(oof_predictions, axis=1)
    overall_oof_f1 = f1_score(df_folds["label_idx"], oof_preds, average="macro", zero_division=0)
    overall_oof_acc = accuracy_score(df_folds["label_idx"], oof_preds)
    
    cv_mean = float(np.mean(fold_f1_scores))
    cv_std = float(np.std(fold_f1_scores, ddof=1))
    
    # Save OOF matrix for ensemble blending
    oof_matrix_path = models_dir / f"{model_alias}_oof.npy"
    np.save(oof_matrix_path, oof_predictions)
    print(f"\nSaved OOF predictions matrix to: {oof_matrix_path}")
    
    print("\n=======================================================")
    print(f"[SUMMARY] {model_alias} 5-Fold Cross-Validation Summary")
    print(f"Fold F1 Scores: {[round(s, 4) for s in fold_f1_scores]}")
    print(f"CV Mean +- Std: {cv_mean:.4f} +- {cv_std:.4f}")
    print(f"Overall OOF Macro F1: {overall_oof_f1:.4f}")
    print(f"Overall OOF Accuracy: {overall_oof_acc:.4f}")
    print("=======================================================")
    print("\nClassification Report on OOF:")
    print(classification_report(df_folds["label_idx"], oof_preds, target_names=CLASSES, digits=4))
    
    # 5. Complete DACK Run
    if dack_run:
        insights = (
            f"{model_alias} 5-Fold CV 완료 (평균 F1: {cv_mean:.4f} +- {cv_std:.4f}, OOF F1: {overall_oof_f1:.4f}). "
            f"Focal Loss 및 Aspect-Ratio 패딩 적용."
        )
        dack.complete_run(
            run_id=dack_run["id"],
            fold_scores=fold_f1_scores,
            oof_metric=overall_oof_f1,
            insights=insights,
            artifact_paths=[str(oof_matrix_path)],
        )
        print(f"\n[OK] Logged completed run {dack_run['id']} to DACK Kanban!")

    return {
        "model_alias": model_alias,
        "model_name": model_name,
        "fold_f1_scores": fold_f1_scores,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "oof_f1": overall_oof_f1,
        "oof_matrix_path": str(oof_matrix_path),
    }


def train_all_ensemble_models():
    """Train the multi-backbone ensemble suite."""
    models_to_train = [
        {
            "model_name": "convnext_small.fb_in22k_ft_in1k_384",
            "model_alias": "convnext_small_384",
            "img_size": 384,
            "batch_size": 16,
            "epochs": 10,
            "lr_head": 5e-4,
            "lr_backbone": 5e-5,
        },
        {
            "model_name": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
            "model_alias": "swin_base_384",
            "img_size": 384,
            "batch_size": 8,
            "epochs": 10,
            "lr_head": 4e-4,
            "lr_backbone": 3e-5,
        },
        {
            "model_name": "tf_efficientnetv2_m.in21k_ft_in1k",
            "model_alias": "efficientnetv2_m_384",
            "img_size": 384,
            "batch_size": 16,
            "epochs": 10,
            "lr_head": 5e-4,
            "lr_backbone": 5e-5,
        },
    ]
    
    results = []
    for cfg in models_to_train:
        res = run_training_experiment(**cfg)
        results.append(res)
        
    print("\n\n=======================================================")
    print("ALL ENSEMBLE MODELS 5-FOLD TRAINING COMPLETE!")
    for r in results:
        print(f"- {r['model_alias']}: CV Mean F1 = {r['cv_mean']:.4f}, OOF F1 = {r['oof_f1']:.4f}")
    print("=======================================================")
    return results


if __name__ == "__main__":
    train_all_ensemble_models()

