import torch
import numpy as np
from utils.compute_geodistance_loss import compute_batch_squared_geodistance_cpu, compute_batch_squared_geodistance_torch
# from geopy.distance import geodesic

def evaluate(model, loader, device, stats):
    """
    Evaluate Model RMSE and non-learning method RMSE.
    """
    model.eval() 
    
    total_set_squared_distance = 0.0 
    total_non_learning_squared_distance = 0.0 
    total_samples = 0
    
    with torch.no_grad(): 
        for images, targets in loader:
            images = images.to(device)
            
            batch_size = images.size(0)
            total_samples += batch_size
            
            
            outputs = model(images)
            
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs
            
            
            if device.type == 'cpu':
                preds = logits.cpu().numpy()
                actuals = targets.numpy()
                
                batch_sq_dist_sum = compute_batch_squared_geodistance_cpu(preds, actuals, stats)
            
            else:
                # GPU 
                preds = logits
                actuals = targets.to(device)
                
                batch_sq_dist_sum = compute_batch_squared_geodistance_torch(preds, actuals, stats)
            
            total_set_squared_distance += batch_sq_dist_sum.item() if device.type != 'cpu' else batch_sq_dist_sum

    
            # non-learning method evaluation
            if device.type == 'cpu':
                preds_normalized = np.zeros((batch_size, 2)) 
                non_learning_batch_sq_dist = compute_batch_squared_geodistance_cpu(preds_normalized, actuals, stats)
            else:
                preds_normalized = torch.zeros((batch_size, 2), device=device)
                non_learning_batch_sq_dist = compute_batch_squared_geodistance_torch(preds_normalized, actuals, stats)

            total_non_learning_squared_distance += non_learning_batch_sq_dist.item() if device.type != 'cpu' else non_learning_batch_sq_dist
    

    rmse = np.sqrt(total_set_squared_distance / total_samples)
    non_learning_rmse = np.sqrt(total_non_learning_squared_distance / total_samples)
    
    return rmse, non_learning_rmse, \
        total_set_squared_distance / total_samples, \
            total_non_learning_squared_distance / total_samples