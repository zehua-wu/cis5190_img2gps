
# import torch
# from torch import nn
# from transformers import ViTModel 


# class CustomViTRegressor(nn.Module):
#     def __init__(self, model_name="google/vit-base-patch16-224", num_classes=2):
#         super().__init__()
        
    #     # 1.  ViT Backbone 
    #     self.backbone = ViTModel.from_pretrained(model_name)
        
    #     # 2.  ViT hidden dim (Base: 768, Large: 1024)
    #     hidden_size = self.backbone.config.hidden_size
        
    #     # 3. design Regression Head
    #     self.regressor = nn.Sequential(
    #         nn.Linear(hidden_size, 256),
    #         nn.ReLU(),
    #         nn.Dropout(0.1),
    #         nn.Linear(256, num_classes) 
    #     )

    # def forward(self, x):
    #     # ViT 的输出是一个对象
    #     outputs = self.backbone(x)
        
    #     # 我们需要取 [CLS] token 的输出，它代表了整张图的特征
    #     # 在 HF 中，这通常存储在 pooler_output 或者 last_hidden_state[:, 0, :]
        
    #     # 方法 A: 使用 pooler_output (如果有)
    #     if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
    #         feature = outputs.pooler_output
    #     # 方法 B: 取 last_hidden_state 的第一个 token ([CLS])
    #     else:
    #         feature = outputs.last_hidden_state[:, 0, :]
            
    #     # 传入回归头
    #     logits = self.regressor(feature)
        
    #     return logits
    
    # def freeze_backbone(self):
        
    #     print("Freezing ViT backbone")
    #     for name, param in self.vit.named_parameters():
            
    #         if "classifier" not in name:
    #             param.requires_grad = False
    #         else:
    #             param.requires_grad = True 

    # def unfreeze_backbone(self):
       
    #     print("Unfreezing backbone for fine-tuning...")
    #     for param in self.vit.parameters():
    #         param.requires_grad = True


import torch
from torch import nn
from transformers import ViTModel


class CustomViTRegressor(nn.Module):
    def __init__(self, model_name="google/vit-base-patch16-224", num_outputs=2, dropout=0.1):
        super().__init__()

        # 1) ViT backbone
        self.backbone = ViTModel.from_pretrained(model_name)
        hidden = self.backbone.config.hidden_size

        # 2) regression head
        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_outputs),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values)

        # prefer pooler_output; fallback to CLS token
        feats = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0, :]
        pred = self.regressor(feats)
        return pred

    def freeze_backbone(self):
        print("Freezing ViT backbone (train regressor only)")
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.regressor.parameters():
            p.requires_grad = True

    def unfreeze_backbone(self):
        print("Unfreezing backbone for fine-tuning")
        for p in self.backbone.parameters():
            p.requires_grad = True
