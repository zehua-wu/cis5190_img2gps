# models/released_baseline.py
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

class CustomResNetModel(nn.Module):
    def __init__(self, num_outputs=2, pretrained=True):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet18(weights=weights)

        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_outputs)  

    def forward(self, x):
        
        return self.resnet(x)
