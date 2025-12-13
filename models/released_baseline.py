
# # resnet-18 backbone model


# import torch
# import torch.nn as nn
# import torchvision.models as models
# import torchvision.transforms as transforms
# from torch.utils.data import DataLoader, Dataset
# from transformers import AutoImageProcessor, AutoModelForImageClassification
# from huggingface_hub import PyTorchModelHubMixin
# from PIL import Image
# import os
# import numpy as np


# class CustomResNetModel(nn.Module, PyTorchModelHubMixin):
#     def __init__(self, model_name="microsoft/resnet-18", num_classes=2):
#         super().__init__()

#         # Load pre-trained ResNet model from Hugging Face
#         self.resnet = AutoModelForImageClassification.from_pretrained(model_name)

#         # Access the Linear layer within the Sequential classifier
#         in_features = self.resnet.classifier[1].in_features  # Accessing the Linear layer within the Sequential

#         # Modify the classifier layer to have the desired number of output classes
#         self.resnet.classifier = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(in_features, num_classes)
#         )

#     def forward(self, x):
#         return self.resnet(x)

#     def save_model(self, save_path):
#         """Save model locally using the Hugging Face format."""
#         self.save_pretrained(save_path)

#     def push_model(self, repo_name):
#         """Push the model to the Hugging Face Hub."""
#         self.push_to_hub(repo_name)



import torch
import torch.nn as nn
import torchvision.models as models

class CustomResNetModel(nn.Module):
    def __init__(self, num_outputs=2, pretrained=True):
        super().__init__()

        # torchvision resnet18
        
        try:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)
        except Exception:
            self.backbone = models.resnet18(pretrained=pretrained)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_outputs)

    def forward(self, x):
        return self.backbone(x)
