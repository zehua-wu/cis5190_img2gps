# vit_model_train.py
from __future__ import annotations

import os
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as T
import torchvision.transforms.functional as TF
import torchvision.models as models

from PIL import Image
import matplotlib.pyplot as plt


# -----------------------------
# Config (edit these)
# -----------------------------
SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 4

DATASET_ROOT = "/home/ubuntu/projects/data/img_dataset/images_reindexed"
CSV_FILE = "/home/ubuntu/projects/data/img_dataset/gt_gps_coords.csv"

EPOCHS_STAGE_1 = 10
EPOCHS_STAGE_2 = 45

LR_HEAD = 2e-3
LR_FINE = 5e-5

WEIGHT_DECAY = 1e-4
LAMBDA_GEO = 1e-3          # 复合loss里 geo项权重：建议从 1e-4/1e-3/1e-2 试
MAX_GRAD_NORM = 1.0        # gradient clipping
USE_AMP = True

IMG_SIZE = 224
SAVE_DIR = "runs_vit_gps"
BEST_CKPT_NAME = "model_modified.pth"
STATS_NAME = "stats.json"


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_columns(df: pd.DataFrame) -> Tuple[str, str, str]:
    # image column
    img_candidates = ["file_name", "image", "filename", "img", "path"]
    lat_candidates = ["latitude", "Latitude", "lat", "Lat"]
    lon_candidates = ["longitude", "Longitude", "lon", "Lon"]

    img_col = next((c for c in img_candidates if c in df.columns), None)
    lat_col = next((c for c in lat_candidates if c in df.columns), None)
    lon_col = next((c for c in lon_candidates if c in df.columns), None)

    if img_col is None or lat_col is None or lon_col is None:
        raise KeyError(
            f"Cannot resolve columns. "
            f"Found columns={df.columns.tolist()}, "
            f"need image in {img_candidates}, lat in {lat_candidates}, lon in {lon_candidates}"
        )
    return img_col, lat_col, lon_col


def denorm_gps(gps_norm: torch.Tensor, stats: Dict[str, float]) -> torch.Tensor:
    # gps_norm: (B,2) -> degrees
    lat = gps_norm[:, 0] * stats["lat_std"] + stats["lat_mean"]
    lon = gps_norm[:, 1] * stats["lon_std"] + stats["lon_mean"]
    return torch.stack([lat, lon], dim=1)


def haversine_squared_m_torch(a_deg: torch.Tensor, b_deg: torch.Tensor) -> torch.Tensor:
    """
    a_deg, b_deg: (B,2) [lat, lon] in degrees
    return: (B,) squared distance in meters^2
    """
    lat1 = torch.deg2rad(a_deg[:, 0])
    lon1 = torch.deg2rad(a_deg[:, 1])
    lat2 = torch.deg2rad(b_deg[:, 0])
    lon2 = torch.deg2rad(b_deg[:, 1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    sin_dlat = torch.sin(dlat * 0.5)
    sin_dlon = torch.sin(dlon * 0.5)

    aa = sin_dlat * sin_dlat + torch.cos(lat1) * torch.cos(lat2) * sin_dlon * sin_dlon
    c = 2.0 * torch.asin(torch.clamp(torch.sqrt(aa), 0.0, 1.0))

    R = 6_371_000.0
    d = R * c
    return d * d


# -----------------------------
# Augmentations
# -----------------------------
class RandomGamma:
    """
    Randomly apply gamma correction to simulate lighting changes.
    gamma < 1 -> brighter, gamma > 1 -> darker
    """
    def __init__(self, gamma_range=(0.6, 1.8), p=0.5):
        self.gmin, self.gmax = gamma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.rand() > self.p:
            return img
        g = float(np.random.uniform(self.gmin, self.gmax))
        return TF.adjust_gamma(img, gamma=g)


def build_train_transform(img_size: int = 224) -> T.Compose:
    # 你想做白天/夜晚增强：核心就是 brightness/contrast + gamma + grayscale 等
    return T.Compose([
        T.Lambda(lambda im: im.convert("RGB")),
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        T.RandomApply([T.ColorJitter(brightness=0.6, contrast=0.6, saturation=0.4, hue=0.05)], p=0.8),
        T.RandomApply([RandomGamma(gamma_range=(0.6, 2.0), p=1.0)], p=0.6),  # 夜晚更暗 / 白天更亮
        T.RandomGrayscale(p=0.1),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.2),
        T.RandomRotation(degrees=8),  # 轻微旋转
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def build_eval_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda im: im.convert("RGB")),
        T.Resize(256),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# -----------------------------
# Dataset / Loader
# -----------------------------
@dataclass
class GPSImageDataset(Dataset):
    df: pd.DataFrame
    root_dir: str
    img_col: str
    lat_col: str
    lon_col: str
    stats: Dict[str, float]
    transform: Optional[Any] = None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        img_name = str(row[self.img_col])
        img_path = os.path.join(self.root_dir, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            # fallback: avoid crashing training
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))

        if self.transform is not None:
            img = self.transform(img)

        lat = float(row[self.lat_col])
        lon = float(row[self.lon_col])

        lat_norm = (lat - self.stats["lat_mean"]) / (self.stats["lat_std"] + 1e-8)
        lon_norm = (lon - self.stats["lon_mean"]) / (self.stats["lon_std"] + 1e-8)
        y = torch.tensor([lat_norm, lon_norm], dtype=torch.float32)

        return img, y


def make_loader(df: pd.DataFrame, split: str, stats: Dict[str, float], root_dir: str) -> DataLoader:
    img_col, lat_col, lon_col = resolve_columns(df)

    transform = build_train_transform(IMG_SIZE) if split == "train" else build_eval_transform(IMG_SIZE)

    ds = GPSImageDataset(
        df=df,
        root_dir=root_dir,
        img_col=img_col,
        lat_col=lat_col,
        lon_col=lon_col,
        stats=stats,
        transform=transform,
    )

    pin = torch.cuda.is_available()
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        num_workers=NUM_WORKERS,
        pin_memory=pin,
        drop_last=False,
    )


# -----------------------------
# Model
# -----------------------------
class CustomViTRegressor(nn.Module):
    def __init__(self, num_outputs: int = 2, dropout: float = 0.1):
        super().__init__()
        self.backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        hidden = self.backbone.hidden_dim
        self.backbone.heads = nn.Identity()

        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.regressor(feats)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.regressor.parameters():
            p.requires_grad = True

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True


# -----------------------------
# Train / Eval (MSE + lambda * geo_rmse_m, AMP, grad clip)
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, stats: Dict[str, float]) -> Tuple[float, float, float, float]:
    """
    Returns:
      rmse_m, baseline_rmse_m, geo_mse_m2, baseline_geo_mse_m2
    baseline: constant prediction at (lat_mean, lon_mean)
    """
    model.eval()
    sq_err_sum = 0.0
    sq_err_baseline_sum = 0.0
    n = 0

    for images, y_norm in loader:
        images = images.to(device, non_blocking=True)
        y_norm = y_norm.to(device, non_blocking=True)

        pred_norm = model(images)

        pred_deg = denorm_gps(pred_norm, stats)
        tgt_deg = denorm_gps(y_norm, stats)

        sq_m = haversine_squared_m_torch(pred_deg, tgt_deg)  # (B,)
        sq_err_sum += float(sq_m.sum().item())

        # baseline: constant (mean lat/lon)
        base_deg = torch.tensor([stats["lat_mean"], stats["lon_mean"]], device=device).view(1, 2).repeat(tgt_deg.size(0), 1)
        sq_m_base = haversine_squared_m_torch(base_deg, tgt_deg)
        sq_err_baseline_sum += float(sq_m_base.sum().item())

        n += tgt_deg.size(0)

    geo_mse_m2 = sq_err_sum / max(n, 1)
    baseline_geo_mse_m2 = sq_err_baseline_sum / max(n, 1)

    rmse_m = math.sqrt(geo_mse_m2)
    baseline_rmse_m = math.sqrt(baseline_geo_mse_m2)
    return rmse_m, baseline_rmse_m, geo_mse_m2, baseline_geo_mse_m2


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch_idx: int,
    stats: Dict[str, float],
    lambda_geo: float,
    max_grad_norm: float,
    scaler: torch.cuda.amp.GradScaler,
    use_amp: bool = True,
    log_every: int = 50,
) -> Tuple[float, Dict[str, float]]:
    model.train()

    amp_enabled = (use_amp and device.type == "cuda")
    total_sum = 0.0
    mse_sum = 0.0
    geo_rmse_sum = 0.0
    n = 0

    for step, (images, y_norm) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        y_norm = y_norm.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            pred_norm = model(images)
            mse_loss = nn.functional.mse_loss(pred_norm, y_norm)

            pred_deg = denorm_gps(pred_norm, stats)
            tgt_deg = denorm_gps(y_norm, stats)

            sq_m = haversine_squared_m_torch(pred_deg, tgt_deg)  # (B,)
            geo_mse_m2 = sq_m.mean()
            geo_rmse_m = torch.sqrt(geo_mse_m2 + 1e-8)

            loss = mse_loss + lambda_geo * geo_rmse_m

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        if max_grad_norm and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        total_sum += loss.item() * bs
        mse_sum += mse_loss.item() * bs
        geo_rmse_sum += geo_rmse_m.item() * bs
        n += bs

        if log_every and (step % log_every == 0):
            print(
                f"[Epoch {epoch_idx} Step {step}/{len(loader)}] "
                f"loss={loss.item():.6f} mse_norm={mse_loss.item():.6f} geo_rmse_m={geo_rmse_m.item():.3f}"
            )

    avg_total = total_sum / max(n, 1)
    logs = {
        "mse_norm": mse_sum / max(n, 1),
        "geo_rmse_m": geo_rmse_sum / max(n, 1),
        "total": avg_total,
    }
    return avg_total, logs


# -----------------------------
# Main
# -----------------------------
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(SAVE_DIR, exist_ok=True)

    df = pd.read_csv(CSV_FILE)
    img_col, lat_col, lon_col = resolve_columns(df)

    # split
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED, shuffle=True)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # stats from train only
    lats = train_df[lat_col].astype(float)
    lons = train_df[lon_col].astype(float)
    stats = {
        "lat_mean": float(lats.mean()),
        "lat_std": float(lats.std()),
        "lon_mean": float(lons.mean()),
        "lon_std": float(lons.std()),
    }
    print("Stats:", stats)

    # Save stats for submission use
    stats_path = os.path.join(SAVE_DIR, STATS_NAME)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats -> {stats_path}")

    # loaders
    train_loader = make_loader(train_df, "train", stats, DATASET_ROOT)
    val_loader = make_loader(val_df, "val", stats, DATASET_ROOT)
    test_loader = make_loader(test_df, "test", stats, DATASET_ROOT)

    # model
    model = CustomViTRegressor(num_outputs=2, dropout=0.1).to(device)

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))

    best_val_rmse = float("inf")
    train_total_curve = []
    train_mse_curve = []
    train_geo_curve = []
    val_rmse_curve = []
    test_rmse_curve = []

    # -------------------------
    # Stage 1: head-only
    # -------------------------
    print("\n=== Stage 1: Train head only ===")
    model.freeze_backbone()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)

    for epoch in range(1, EPOCHS_STAGE_1 + 1):
        train_loss, logs = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            stats=stats,
            lambda_geo=LAMBDA_GEO,
            max_grad_norm=MAX_GRAD_NORM,
            scaler=scaler,
            use_amp=USE_AMP,
        )

        val_rmse, val_base_rmse, val_geo_mse2, _ = evaluate(model, val_loader, device, stats)
        test_rmse, _, _, _ = evaluate(model, test_loader, device, stats)

        train_total_curve.append(train_loss)
        train_mse_curve.append(logs["mse_norm"])
        train_geo_curve.append(logs["geo_rmse_m"])
        val_rmse_curve.append(val_rmse)
        test_rmse_curve.append(test_rmse)

        print(
            f"[Stage1 Epoch {epoch}] "
            f"train_total={train_loss:.6f} mse_norm={logs['mse_norm']:.6f} geo_rmse_m={logs['geo_rmse_m']:.3f} | "
            f"val_rmse={val_rmse:.2f}m (base={val_base_rmse:.2f}m) | test_rmse={test_rmse:.2f}m"
        )

    # -------------------------
    # Stage 2: full finetune
    # -------------------------
    print("\n=== Stage 2: Fine-tune whole model ===")
    model.unfreeze_backbone()
    optimizer = optim.AdamW(model.parameters(), lr=LR_FINE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    for epoch in range(EPOCHS_STAGE_1 + 1, EPOCHS_STAGE_1 + EPOCHS_STAGE_2 + 1):
        train_loss, logs = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            stats=stats,
            lambda_geo=LAMBDA_GEO,
            max_grad_norm=MAX_GRAD_NORM,
            scaler=scaler,
            use_amp=USE_AMP,
        )

        val_rmse, val_base_rmse, _, _ = evaluate(model, val_loader, device, stats)
        test_rmse, _, _, _ = evaluate(model, test_loader, device, stats)

        train_total_curve.append(train_loss)
        train_mse_curve.append(logs["mse_norm"])
        train_geo_curve.append(logs["geo_rmse_m"])
        val_rmse_curve.append(val_rmse)
        test_rmse_curve.append(test_rmse)

        print(
            f"[Stage2 Epoch {epoch}] "
            f"train_total={train_loss:.6f} mse_norm={logs['mse_norm']:.6f} geo_rmse_m={logs['geo_rmse_m']:.3f} | "
            f"val_rmse={val_rmse:.2f}m (base={val_base_rmse:.2f}m) | test_rmse={test_rmse:.2f}m"
        )

        scheduler.step(val_rmse)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            ckpt_path = os.path.join(SAVE_DIR, BEST_CKPT_NAME)
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved best checkpoint -> {ckpt_path} (val_rmse={best_val_rmse:.2f}m)")

    # Final test with best
    ckpt_path = os.path.join(SAVE_DIR, BEST_CKPT_NAME)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.to(device)

    test_rmse, test_base_rmse, _, _ = evaluate(model, test_loader, device, stats)
    print(f"\n=== FINAL TEST === rmse={test_rmse:.2f}m | baseline={test_base_rmse:.2f}m")

    # plots
    os.makedirs(os.path.join(SAVE_DIR, "plots"), exist_ok=True)
    epochs = list(range(1, len(train_total_curve) + 1))

    plt.figure()
    plt.plot(epochs, val_rmse_curve, label="Val RMSE (m)")
    plt.plot(epochs, test_rmse_curve, label="Test RMSE (m)")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE (m)")
    plt.title("Val/Test RMSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "plots", "rmse_curve.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, train_total_curve, label="Train Total Loss")
    plt.plot(epochs, train_mse_curve, label="Train MSE(norm)")
    plt.plot(epochs, train_geo_curve, label="Train Geo RMSE(m)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / meters")
    plt.title("Train Loss Components")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "plots", "train_loss_components.png"), dpi=200)
    plt.close()

    print(f"Saved plots -> {os.path.join(SAVE_DIR, 'plots')}")
    print("Done.")


if __name__ == "__main__":
    main()
