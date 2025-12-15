# # data/build.py
# from torch.utils.data import DataLoader
# from .dataset import GPSImageDataset
# from .transforms import transform, inference_transform


# def _loader_train(cfg, is_train=True):
#     # 1. Dataset
#     # transform = transform(is_train)
#     dataset = GPSImageDataset(cfg.data_path, transform=transform)
    
#     # 2. DataLoader
#     train_loader = DataLoader(
#         dataset,
#         batch_size=cfg.batch_size,
#         shuffle=is_train,
#     )
#     return train_loader



# def _loader_test(cfg, is_train=False):
#     # 1. Dataset
#     # transform = inference_transform(is_train)
#     # dataset = GPSImageDataset(cfg.data_path, transform=transform)

#     # Retrieve normalization parameters from the training dataset
#     lat_mean = cfg.data_path.latitude_mean
#     lat_std = cfg.data_path.latitude_std
#     lon_mean = cfg.data_path.longitude_mean
#     lon_std = cfg.data_path.longitude_std

#     dataset = GPSImageDataset(cfg.data_path, 
#                               transform=transform,
#                               lat_mean=lat_mean,
#                               lat_std=lat_std,
#                               lon_mean=lon_mean,
#                               lon_std=lon_std)
    
#     # 2. DataLoader
#     test_loader = DataLoader(
#         dataset,
#         batch_size=cfg.batch_size,
#         shuffle=is_train,
#     )
#     return test_loader



# # Retrieve normalization parameters from the training dataset
# # lat_mean = train_dataset.latitude_mean
# # lat_std = train_dataset.latitude_std
# # lon_mean = train_dataset.longitude_mean
# # lon_std = train_dataset.longitude_std

# # # Create the validation dataset and dataloader using training mean and std
# # val_dataset = GPSImageDataset(
# #     hf_dataset=dataset_test,
# #     transform=inference_transform,
# #     lat_mean=lat_mean,
# #     lat_std=lat_std,
# #     lon_mean=lon_mean,
# #     lon_std=lon_std
# # )
# # val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)




from torch.utils.data import DataLoader
from .dataset import GPSImageDataset
from .transforms import get_transforms

def make_loader(data_source, batch_size, split, stats=None, root_dir="", num_workers=4):
    """
    Args:
        data_source: split DataFrame
        batch_size
        split: 'train' or 'val'
        stats
        root_dir: 
        num_workers: num of DataLoader workers
    """
    # 1. transforms (augmentation on train, resize-only on test)
    transform = get_transforms(split)
    
    # 2. Dataset instanstiation
    dataset = GPSImageDataset(
        data_source, 
        transform=transform, 
        stats=stats, 
        root_dir=root_dir
    )
    
    # 3. return DataLoader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'), 
        num_workers=num_workers,
        pin_memory=True
    )


