import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from data.build import make_loader
from utils.compute_geodistance_loss import compute_batch_squared_geodistance_torch 
from models.vit_model import CustomViTRegressor
from engine.trainer import train_one_epoch
from engine.inference import evaluate
import matplotlib.pyplot as plt
import os

def main():
    # 配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 32 
    LR_HEAD = 2e-3  # Stage 1 LR for training task head only
    LR_FINE = 5e-5  # Stage 2 LR for fine-tuning whole model
    DATASET_ROOT = "./data/zh_images" # jpg formatted images
    CSV_FILE = "./data/zh_metadata.csv" # corresponding csv file for lat/on
    EPOCHS_STAGE_1 = 10  # frozen training epochs
    EPOCHS_STAGE_2 = 45 # unfrozen epochs 
    
    print(f"Using Device: {DEVICE}")

    # --- A. 数据准备 ---
    # 假设您已经有了 train_df, test_df 和 stats
    # 注意：ViT base-patch16-224 需要输入图片是 224x224
    # 请确保 get_transforms 里 Resize 是 (224, 224)
    
    full_csv = pd.read_csv(CSV_FILE)
    
    train_df, temp_df = train_test_split(full_csv, test_size=0.2, random_state=42, shuffle=True)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, shuffle=True)

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    
    if 'latitude' in train_df.columns:
        lats, lons = train_df['latitude'], train_df['longitude']
    else:
        lats, lons = train_df['Latitude'], train_df['Longitude']
    
    stats = {
        'lat_mean': lats.mean(),
        'lat_std': lats.std(),
        'lon_mean': lons.mean(),
        'lon_std': lons.std()
    }


    train_loader = make_loader(train_df, BATCH_SIZE, 'train', stats, root_dir=DATASET_ROOT)
    val_loader   = make_loader(val_df,   BATCH_SIZE, 'val',   stats, root_dir=DATASET_ROOT)
    test_loader  = make_loader(test_df,  BATCH_SIZE, 'test',  stats, root_dir=DATASET_ROOT)


    
    model = CustomViTRegressor(model_name="google/vit-base-patch16-224", num_outputs=2)
    model.to(DEVICE)
    
    criterion = nn.MSELoss() #
    
    best_rmse = float('inf')
    train_mse_curve = []
    val_rmse_curve = []
    val_geo_mse_curve = []

    test_rmse_curve = []
    test_geo_mse_curve = []

    # ==========================================
    # STAGE 1: Linear Probing 
    # ==========================================
    print("\n Starting Stage 1: Training Head Only...")
    model.freeze_backbone()
    
    # 定义优化器：只更新 requires_grad=True 的参数 (即 Head)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD)
    
    for epoch in range(1, EPOCHS_STAGE_1 + 1):
        train_loss, _ = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        DEVICE,
        epoch_idx=epoch
    )

        val_rmse, baseline_rmse, val_geo_mse, baseline_loss = evaluate(model, val_loader, DEVICE, stats)

        # 记录曲线
        train_mse_curve.append(train_loss)
        val_rmse_curve.append(val_rmse)
        val_geo_mse_curve.append(val_geo_mse)

        # （可选，不严格）每个 epoch 偷看一次 test 用来画曲线
        test_rmse, _, test_geo_mse, _ = evaluate(model, test_loader, DEVICE, stats)
        test_rmse_curve.append(test_rmse)
        test_geo_mse_curve.append(test_geo_mse)

        print(f"Stage 1 Epoch {epoch}: Train MSE {train_loss:.4f} | Val RMSE: {val_rmse:.2f}m | Baseline: {baseline_rmse:.2f}m")


    # ==========================================
    # STAGE 2: Full Fine-tuning (解冻 Backbone)
    # ==========================================
    print("\n Starting Stage 2: Fine-tuning Whole Model...")
    model.unfreeze_backbone()
    
    # 重新定义优化器：更新所有参数，但使用极小的学习率
    optimizer = optim.AdamW(model.parameters(), lr=LR_FINE, weight_decay=1e-4)
    
    # 可选：学习率调度器 (当 Loss 不降时自动减小 LR)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    for epoch in range(EPOCHS_STAGE_1 + 1, EPOCHS_STAGE_1 + EPOCHS_STAGE_2 + 1):
        train_loss, _ = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        DEVICE,
        epoch_idx=epoch
    )

        val_rmse, baseline_rmse, val_geo_mse, baseline_loss = evaluate(model, val_loader, DEVICE, stats)

        # 记录曲线
        train_mse_curve.append(train_loss)
        val_rmse_curve.append(val_rmse)
        val_geo_mse_curve.append(val_geo_mse)

        # （可选，不严格）test 曲线
        test_rmse, _, test_geo_mse, _ = evaluate(model, test_loader, DEVICE, stats)
        test_rmse_curve.append(test_rmse)
        test_geo_mse_curve.append(test_geo_mse)

        print(f"Stage 2 Epoch {epoch}: Train MSE: {train_loss:.4f} | Val RMSE: {val_rmse:.2f}m | Baseline: {baseline_rmse:.2f}m")

        scheduler.step(val_rmse)

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save(model.state_dict(), "best_vit_gps.pth")
            print(f"Saved Best Model with RMSE: {best_rmse:.2f}m")

    # Test Set RMSE
    print("\n Loading best checkpoint and evaluating on TEST...")
    model.load_state_dict(torch.load("best_vit_gps.pth", map_location=DEVICE))
    model.to(DEVICE)

    test_rmse, test_baseline_rmse, test_geo_mse, test_baseline_geo_mse = evaluate(model, test_loader, DEVICE, stats)
    print(f"Final TEST: RMSE={test_rmse:.2f}m | Baseline={test_baseline_rmse:.2f}m")

    # PLOT
    os.makedirs("plots", exist_ok=True)

    epochs = list(range(1, len(train_mse_curve) + 1))

    # 图1：Val RMSE（米）最直观
    plt.figure()
    plt.plot(epochs, val_rmse_curve, label="Val RMSE (m)")
    # 如果启用了 test 曲线记录，可以取消注释
    plt.plot(epochs, test_rmse_curve, label="Test RMSE (m)")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE (m)")
    plt.title("Validation RMSE Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/vit_val_rmse.png", dpi=200)
    plt.close()

    # 图2：Loss 曲线（注意量纲不同：train 是 normalized MSE，val 是 geo MSE(m^2)）
    plt.figure()
    plt.plot(epochs, train_mse_curve, label="Train MSE (normalized lat/lon)")
    plt.plot(epochs, val_geo_mse_curve, label="Val Geo MSE (m^2)")
    # 可选
    plt.plot(epochs, test_geo_mse_curve, label="Test Geo MSE (m^2)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train/Val Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/vit_loss_curves.png", dpi=200)
    plt.close()

    print("Saved plots to plots/vit_val_rmse.png and plots/vit_loss_curves.png")



if __name__ == "__main__":
    main()