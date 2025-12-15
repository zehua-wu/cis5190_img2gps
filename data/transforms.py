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




# import torchvision.transforms as transforms

# def get_transforms(split='train'):
#     # ImageNet 
#     mean = [0.485, 0.456, 0.406]
#     std  = [0.229, 0.224, 0.225]

#     if split == 'train':
#         return transforms.Compose([
#             transforms.RandomResizedCrop(224),
#             transforms.RandomHorizontalFlip(),
#             transforms.ColorJitter(brightness=0.2, contrast=0.2),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std)
#         ])
#     else: # val / test / inference
#         return transforms.Compose([
#             transforms.Resize(256),
#             transforms.CenterCrop(224),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std)
#         ])





# data/transforms.py
from __future__ import annotations

import random
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class RandomGamma:
    """用 gamma 模拟白天/晚上曝光变化：gamma>1 更暗（夜晚感），gamma<1 更亮。"""
    def __init__(self, gamma_range=(0.7, 1.8), p=0.5):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        gamma = random.uniform(*self.gamma_range)
        return F.adjust_gamma(img, gamma=gamma, gain=1.0)


def get_transforms(split: str, img_size: int = 224) -> T.Compose:
    split = split.lower()

    if split == "train":
        return T.Compose([
            T.Lambda(lambda img: img.convert("RGB")),

            # 轻微随机裁剪/缩放：别太狠（GPS回归很吃场景）
            T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),

            # 轻微旋转/平移（手机拍摄姿态变化）
            T.RandomApply([
                T.RandomAffine(
                    degrees=12,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                    shear=5,
                    interpolation=T.InterpolationMode.BILINEAR,
                )
            ], p=0.6),

            # 亮度/对比度/饱和度/色调（白天/阴天/室内差异）
            T.RandomApply([
                T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.05)
            ], p=0.8),

            # 专门再加一层“曝光/夜晚感”
            RandomGamma(gamma_range=(0.7, 2.0), p=0.5),

            # 轻微模糊（对焦/运动模糊）
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),

            # 不建议 vertical flip；horizontal flip 是否用看你的数据：
            # 如果是街景类、方向信息不强，可以加；如果有文字/路标方向很重要，就别加。
            # T.RandomHorizontalFlip(p=0.3),

            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    # val / test: 一定要 deterministic，和你 submission/model.py 的 transform 保持一致
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize(256),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
