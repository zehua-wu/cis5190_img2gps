
import torch
from torch import nn
from transformers import ViTModel 


class CustomViTRegressor(nn.Module):
    def __init__(self, model_name="google/vit-base-patch16-224", num_classes=2):
        super().__init__()
        
        # 1.  ViT Backbone 
        self.backbone = ViTModel.from_pretrained(model_name)
        
        # 2.  ViT hidden dim (Base: 768, Large: 1024)
        hidden_size = self.backbone.config.hidden_size
        
        # 3. design Regression Head
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes) 
        )

    def forward(self, x):
        # ViT 的输出是一个对象
        outputs = self.backbone(x)
        
        # 我们需要取 [CLS] token 的输出，它代表了整张图的特征
        # 在 HF 中，这通常存储在 pooler_output 或者 last_hidden_state[:, 0, :]
        
        # 方法 A: 使用 pooler_output (如果有)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            feature = outputs.pooler_output
        # 方法 B: 取 last_hidden_state 的第一个 token ([CLS])
        else:
            feature = outputs.last_hidden_state[:, 0, :]
            
        # 传入回归头
        logits = self.regressor(feature)
        
        return logits
    
    def freeze_backbone(self):
        
        print("Freezing ViT backbone")
        for name, param in self.vit.named_parameters():
            
            if "classifier" not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True 

    def unfreeze_backbone(self):
       
        print("Unfreezing backbone for fine-tuning...")
        for param in self.vit.parameters():
            param.requires_grad = True