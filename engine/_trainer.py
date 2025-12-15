# engine/trainer.py
from __future__ import annotations

from typing import Dict, Tuple, Optional

import torch
import torch.nn.functional as F


def _denorm_gps(gps_norm: torch.Tensor, stats: dict) -> torch.Tensor:
    """
    gps_norm: (B,2) normalized lat/lon
    return:   (B,2) lat/lon in degrees
    """
    lat = gps_norm[:, 0] * stats["lat_std"] + stats["lat_mean"]
    lon = gps_norm[:, 1] * stats["lon_std"] + stats["lon_mean"]
    return torch.stack([lat, lon], dim=1)


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch_idx: int,
    stats: dict,
    compute_batch_squared_geodistance_torch,  # 直接把函数传进来，避免循环import
    lambda_geo: float = 1e-3,
    max_grad_norm: float = 1.0,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = True,
    log_every: int = 50,
) -> Tuple[float, Dict[str, float]]:
    """
    Returns:
      avg_total_loss, logs dict (mse_norm, geo_rmse_m, total)
    """
    model.train()

    total_loss_sum = 0.0
    mse_sum = 0.0
    geo_rmse_sum = 0.0
    n = 0

    amp_enabled = (use_amp and device.type == "cuda")
    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    for step, batch in enumerate(loader):
        # batch: (images, gps_norm)
        images, gps_norm = batch
        images = images.to(device, non_blocking=True)
        gps_norm = gps_norm.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            pred_norm = model(images)  # (B,2) normalized lat/lon

            # 1) MSE in normalized space
            mse_loss = F.mse_loss(pred_norm, gps_norm)

            # 2) Geo loss in meters
            pred_deg = _denorm_gps(pred_norm, stats)   # (B,2) degrees
            tgt_deg  = _denorm_gps(gps_norm, stats)    # (B,2) degrees

            # returns squared meters (B,) or (B,1) depending on your util
            sq_m = compute_batch_squared_geodistance_torch(pred_deg, tgt_deg)
            if sq_m.ndim > 1:
                sq_m = sq_m.view(-1)
            geo_mse_m2 = sq_m.mean()
            geo_rmse_m = torch.sqrt(geo_mse_m2 + 1e-8)  # meters

            loss = mse_loss + lambda_geo * geo_rmse_m

        # backward (AMP)
        scaler.scale(loss).backward()

        # grad clipping needs unscale first
        scaler.unscale_(optimizer)
        if max_grad_norm is not None and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        total_loss_sum += loss.item() * bs
        mse_sum += mse_loss.item() * bs
        geo_rmse_sum += geo_rmse_m.item() * bs
        n += bs

        if log_every and (step % log_every == 0):
            print(
                f"[Epoch {epoch_idx} Step {step}/{len(loader)}] "
                f"loss={loss.item():.6f} mse={mse_loss.item():.6f} geo_rmse_m={geo_rmse_m.item():.3f}"
            )

    avg_total = total_loss_sum / max(n, 1)
    logs = {
        "mse_norm": mse_sum / max(n, 1),
        "geo_rmse_m": geo_rmse_sum / max(n, 1),
        "total": avg_total,
    }
    return avg_total, logs
