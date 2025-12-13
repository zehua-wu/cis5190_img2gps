import torch
import torch.nn as nn
import torchvision.models as models

class CustomViTRegressor(nn.Module):
    def __init__(self, num_outputs=2, dropout=0.1):
        super().__init__()
        
        # Torchvision ViT Backbone
        self.backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        hidden = self.backbone.hidden_dim
        self.backbone.heads = nn.Identity()

        # Regression Head
        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_outputs),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(pixel_values)
        pred = self.regressor(feats)
        return pred

    def freeze_backbone(self):
        print("Freezing ViT backbone (train regressor only)")
        # Freeze the main transformer parts
        for p in self.backbone.parameters():
            p.requires_grad = False
        
        # Ensure regressor is trainable
        for p in self.regressor.parameters():
            p.requires_grad = True

    def unfreeze_backbone(self):
        print("Unfreezing backbone for fine-tuning")
        for p in self.backbone.parameters():
            p.requires_grad = True