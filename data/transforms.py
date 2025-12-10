# import torchvision.transforms as transforms

# transform = transforms.Compose([
#     transforms.RandomResizedCrop(224),  # Random crop and resize to 224x224
#     transforms.RandomHorizontalFlip(),  # Random horizontal flip
#     transforms.RandomRotation(degrees=15),  # Random rotation between -15 and 15 degrees
#     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Random color jitter
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                          std=[0.229, 0.224, 0.225])
# ])

# # Optionally, you can create a separate transform for inference without augmentations
# inference_transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                          std=[0.229, 0.224, 0.225])
# ])



# # # Create the training dataset and dataloader
# # train_dataset = GPSImageDataset(hf_dataset=dataset_train, transform=transform)
# # train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# # # Retrieve normalization parameters from the training dataset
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




import torchvision.transforms as transforms

def get_transforms(split='train'):
    # ImageNet 
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == 'train':
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else: # val / test / inference
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])