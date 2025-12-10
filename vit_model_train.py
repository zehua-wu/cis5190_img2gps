import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from data import make_loader
from utils.compute_geodistance_loss import compute_batch_squared_geodistance_torch 
from models import CustomViTRegressor
from engine.trainer import train_one_epoch
from engine.inference import evaluate


def main():
    # 配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 16 
    LR_HEAD = 1e-3  # Stage 1 LR for training task head only
    LR_FINE = 1e-5  # Stage 2 LR for fine-tuning whole model
    DATASET_ROOT = "./data/zh_images" # jpg formatted images
    CSV_FILE = "./data/zh_metadata.csv" # corresponding csv file for lat/on
    EPOCHS_STAGE_1 = 5  # frozen training epochs
    EPOCHS_STAGE_2 = 35 # unfrozen epochs 
    
    print(f"Using Device: {DEVICE}")

    # --- A. 数据准备 ---
    # 假设您已经有了 train_df, test_df 和 stats
    # 注意：ViT base-patch16-224 需要输入图片是 224x224
    # 请确保 get_transforms 里 Resize 是 (224, 224)
    
    full_csv = pd.read_csv(CSV_FILE)
    
    # lazy landing 
    train_df, test_df = train_test_split(full_csv, test_size=0.2, random_state=42, shuffle=True)
    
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
    val_loader = make_loader(test_df, BATCH_SIZE, 'val', stats, root_dir=DATASET_ROOT)

    
    model = CustomViTRegressor(model_name="google/vit-base-patch16-224", num_classes=2)
    model.to(DEVICE)
    
    criterion = nn.MSELoss() #
    
    best_rmse = float('inf')

    # ==========================================
    # STAGE 1: Linear Probing 
    # ==========================================
    print("\n🚀 Starting Stage 1: Training Head Only...")
    model.freeze_backbone()
    
    # 定义优化器：只更新 requires_grad=True 的参数 (即 Head)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD)
    
    for epoch in range(1, EPOCHS_STAGE_1 + 1):
        train_loss = train_one_epoch(model, 
                                     train_loader, 
                                     optimizer, 
                                     criterion, 
                                     DEVICE, 
                                     epoch)
        
        # 验证 (使用您自己的 evaluate 函数)
        # val_rmse, baseline_rmse = evaluate(model, val_loader, DEVICE, stats)
        # print(f"Stage 1 Epoch {epoch}: Train Loss {train_loss:.4f} | Val RMSE: {val_rmse:.2f}m")

    # ==========================================
    # STAGE 2: Full Fine-tuning (解冻 Backbone)
    # ==========================================
    print("\n🚀 Starting Stage 2: Fine-tuning Whole Model...")
    model.unfreeze_backbone()
    
    # 重新定义优化器：更新所有参数，但使用极小的学习率
    optimizer = optim.AdamW(model.parameters(), lr=LR_FINE, weight_decay=1e-4)
    
    # 可选：学习率调度器 (当 Loss 不降时自动减小 LR)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    for epoch in range(EPOCHS_STAGE_1 + 1, EPOCHS_STAGE_1 + EPOCHS_STAGE_2 + 1):
        train_loss = train_one_epoch(model, 
                                     train_loader, 
                                     optimizer, 
                                     criterion, 
                                     DEVICE, 
                                     epoch)
        
        # 验证
        # val_rmse, baseline_rmse = evaluate(model, val_loader, DEVICE, stats)
        
        print(f"Epoch {epoch}: Train MSE: {train_loss:.4f} | Val RMSE: {val_rmse:.2f}m | Baseline: {baseline_rmse:.2f}m")
        
        # 更新 Scheduler
        scheduler.step(val_rmse)
        
        # 保存最佳模型
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save(model.state_dict(), "best_vit_gps.pth")
            print(f"Saved Best Model with RMSE: {best_rmse:.2f}m")

if __name__ == "__main__":
    main()