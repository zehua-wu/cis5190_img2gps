import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
# from datasets import load_dataset  
import numpy as np
import os
from sklearn.model_selection import train_test_split
import pandas as pd
from models.released_baseline import CustomResNetModel
from data.build import make_loader
from engine.trainer import train_one_epoch
from engine.inference import evaluate



def main(tranfer_learning=None):
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 32
    LR = 0.001
    NUM_EPOCHS = 40
    # MODEL_NAME = "microsoft/resnet-18"    
    DATASET_ROOT = "./data/zh_images" # jpg formatted images
    CSV_FILE = "./data/zh_metadata.csv" # corresponding csv file for lat/on
    

    print(f"Using device: {DEVICE}")

   
    full_csv = pd.read_csv(CSV_FILE)
    
    # lazy landing 
    train_df, test_df = train_test_split(full_csv, test_size=0.2, random_state=42, shuffle=True)
    # X_train, X_test, y_train, y_test = train_test_split(X, full_csv, test_size=0.2, random_state=42, shuffle=True)


    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    print(f"Split result -> Train: {len(train_df)} images, Val: {len(test_df)} images")

   
    print("Computing stats in training dataset")
    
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
    print(stats) 

    # step4:  build-up DataLoader 
    train_loader = make_loader(train_df, BATCH_SIZE, 'train', stats, root_dir=DATASET_ROOT)
    val_loader = make_loader(test_df, BATCH_SIZE, 'val', stats, root_dir=DATASET_ROOT)

    # step5: model init
    model = CustomResNetModel(num_outputs=2, pretrained=True).to(DEVICE)


    # if tranfer_learning:
    #     print("Using Transfer Learning: Freeze Backbone Layers")
    #     for param in model.parameters():
    #         param.requires_grad = False
    #     for param in model.resnet.classifier.parameters():
    #         param.requires_grad = True
    if tranfer_learning:
        print("Using Transfer Learning: Freeze Backbone Layers")
        for param in model.resnet.parameters():
            param.requires_grad = False
        for param in model.resnet.fc.parameters():
            param.requires_grad = True
    
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)
    criterion = nn.MSELoss()

    
   
    best_rmse = float('inf')

    for epoch in range(NUM_EPOCHS):
        # print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        # Train
        train_avg_loss,  _ = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, epoch_idx=epoch+1)
        
        # Validate
        test_rmse, non_learning_rmse, test_loss, non_learning_loss = evaluate(model, val_loader, DEVICE, stats)
        
        scheduler.step()
        
        print(f"Train MSE Loss: {train_avg_loss:.2f}")
        print(f"Test Loss (meters^2): {test_loss:.2f}, Non-learning Loss (meters^2): {non_learning_loss:.2f}")
        print(f"Test RMSE (meters): {test_rmse:.2f}, Non-learning RMSE (meters): {non_learning_rmse:.2f}")
        
        # Save Best
        if test_rmse < best_rmse:
            best_rmse = test_rmse
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved Best Model")
        print()
    print("Training Complete.")

if __name__ == '__main__':
    main(True)