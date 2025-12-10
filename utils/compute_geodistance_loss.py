import numpy as np
from geopy.distance import geodesic
import torch






def compute_batch_squared_geodistance_cpu(preds, 
                                 targets, 
                                 stats):
    """
         cpu version 

    Compute batch total squared geodesic distance and then collect at evaluate function to compute RMSE
    geopy only supports CPU numpy arrays.
    
    Args:
        preds (np.ndarray): Predicted normalized GPS coordinates of shape (N, 2).
        targets (np.ndarray): Actual normalized GPS coordinates of shape (N, 2).
        stats (dict): Dictionary containing 'lat_mean', 'lat_std', 'lon_mean', 'lon_std'
    """


    lat_mean, lat_std = stats['lat_mean'], stats['lat_std']
    lon_mean, lon_std = stats['lon_mean'], stats['lon_std']
    
    N = preds.shape[0]
    total_squared_distance = 0.0

    # scale-back to original GPS coordinates range
    pred_lat = preds[:, 0] * lat_std + lat_mean
    pred_lon = preds[:, 1] * lon_std + lon_mean

    target_lat = targets[:, 0] * stats['lat_std'] + stats['lat_mean']
    target_lon = targets[:, 1] * stats['lon_std'] + stats['lon_mean']
    
    for i in range(N):
        
        # Compute geodesic distance in meters
        distance = geodesic((pred_lat[i], pred_lon[i]), (target_lat[i], target_lon[i])).meters
        
        total_squared_distance += distance ** 2
    
    # rmse = np.sqrt(total_squared_distance / N)
    
    return total_squared_distance # Total Squared Distance sum over batch





def compute_batch_squared_geodistance_torch(preds, targets, stats):
    """
    Compute batch total squared geodesic distance and then collect at evaluate function to compute RMSE
    for GPU using Haversine formula
    
    Args:
        preds (torch.Tensor): Normalized predictions (N, 2)
        targets (torch.Tensor): Normalized ground truth (N, 2)
        stats (dict): Dictionary with 'lat_mean', 'lat_std', 'lon_mean', 'lon_std'
                      values can be float or tensors.
    """
    R = 6371000.0


    pred_lat = preds[:, 0] * stats['lat_std'] + stats['lat_mean']
    pred_lon = preds[:, 1] * stats['lon_std'] + stats['lon_mean']
    
    target_lat = targets[:, 0] * stats['lat_std'] + stats['lat_mean']
    target_lon = targets[:, 1] * stats['lon_std'] + stats['lon_mean']

    # -----------------------------------------------------------
    # 2. Haversine (Meters)
    # -----------------------------------------------------------
    # convert to radians
    pred_lat_rad, pred_lon_rad = torch.deg2rad(pred_lat), torch.deg2rad(pred_lon)
    target_lat_rad, target_lon_rad = torch.deg2rad(target_lat), torch.deg2rad(target_lon)
    
    dlat = target_lat_rad - pred_lat_rad
    dlon = target_lon_rad - pred_lon_rad
    
    a = torch.sin(dlat / 2)**2 + \
        torch.cos(pred_lat_rad) * torch.cos(target_lat_rad) * torch.sin(dlon / 2)**2
    
    c = 2 * torch.atan2(torch.sqrt(a), torch.sqrt(1 - a))
    
    distances = R * c  # N dim
    
    
    # mse = torch.mean(distances ** 2)  # Mean Squared Error
    # rmse = torch.sqrt(mse)            # Root Mean Squared Error
    
    return distances.pow(2).sum()  # Total Squared Distance sum over batch