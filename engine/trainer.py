

import torch
from tqdm import tqdm

def train_one_epoch(model, 
                    loader, 
                    optimizer, 
                    criterion, 
                    device,
                    epoch_idx=None):
    """
    run one epoch

    Args:
        model
        loader
        optimizer
        criterion
        device
        epoch_idx: current epoch index (optional)
    
    Returns:
        avg epoch loss
        batch loss
    """
    
    model.train() 
    running_loss = 0.0
    batch_loss = []
    
    desc = f"Epoch {epoch_idx} Train" if epoch_idx is not None else "Training"
    loop = tqdm(loader, desc=desc, leave=True)
    
    for batch_idx, (images, targets) in enumerate(loop):
        # 1. attach data to GPU / cpu
        images = images.to(device)
        targets = targets.to(device)

        # print(targets[0])
        
        # 2. zero_grad
        optimizer.zero_grad()
        
        # 3. forward pass
        # 注意：Hugging Face 模型输出是对象，需要取 .logits
        outputs = model(images)
        if hasattr(outputs, 'logits'):
            preds = outputs.logits
        else:
            preds = outputs
        
        # 4. compute loss
        # outputs.logits shape: [Batch, 2]
        # targets shape: [Batch, 2]
        loss = criterion(preds, targets)

        # 5. backward pass
        loss.backward()
        
        # 6. update weights
        optimizer.step()

        
        running_loss += loss.item()
        batch_loss.append(loss.item())
        
        # loop.set_postfix(loss=loss.item()) 
        # --- 更新进度条显示 ---
        # set_postfix 会在进度条右侧显示字典里的内容
        # step: 当前 batch 索引 / 总 batch 数
        # loss: 当前 batch 的 loss (保留4位小数)
        # lr: 当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        loop.set_postfix({
            'step': f"{batch_idx+1}/{len(loader)}",
            'loss': f"{loss:.4f}",
            'lr': f"{current_lr:.6f}"
        })
        
    avg_loss = running_loss / len(loader)

    return avg_loss, batch_loss