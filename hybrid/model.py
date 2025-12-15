# Hybrid ViT: regression + kNN retrieval (gallery loaded from model.pt via state_dict).

import math
import numpy as np
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

R_EARTH = 6371000.0
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def _load_batch(paths):
    xs = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Failed to read image: {p}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (224,224), interpolation=cv2.INTER_LINEAR)
        im = im.astype(np.float32)/255.0
        im = (im - IMNET_MEAN) / IMNET_STD
        im = np.transpose(im, (2,0,1))
        xs.append(im)
    x = torch.from_numpy(np.stack(xs, axis=0))
    return x

def xy_to_latlon(x, y, lat0, lon0):
    lat0_r = math.radians(lat0)
    lat = lat0 + (y / R_EARTH) * (180.0 / math.pi)
    lon = lon0 + (x / (R_EARTH * math.cos(lat0_r))) * (180.0 / math.pi)
    return lat, lon

class Model(nn.Module):
    def __init__(self, emb_dim=256, dropout=0.1):
        super().__init__()
        try:
            vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        except Exception:
            vit = models.vit_b_16(weights=None)

        hidden = vit.hidden_dim
        vit.heads = nn.Identity()
        self.backbone = vit

        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, emb_dim),
        )

        self.lat0 = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.lon0 = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.alpha = nn.Parameter(torch.tensor(0.4), requires_grad=False)
        self.topk  = nn.Parameter(torch.tensor(20), requires_grad=False)
        self.tau   = nn.Parameter(torch.tensor(0.07), requires_grad=False)

        self.register_buffer("gallery_emb", torch.empty(0, emb_dim, dtype=torch.float16))
        self.register_buffer("gallery_latlon", torch.empty(0, 2, dtype=torch.float32))

        self.device = torch.device("cpu")
        self.to(self.device)
        self.eval()

    @torch.inference_mode()
    def predict(self, batch):
        x = _load_batch(batch).to(self.device)
        feat = self.backbone(x)

        xy = self.regressor(feat).float().cpu().numpy()
        lat0 = float(self.lat0.item())
        lon0 = float(self.lon0.item())
        pred_reg = []
        for i in range(xy.shape[0]):
            lat, lon = xy_to_latlon(float(xy[i,0]), float(xy[i,1]), lat0, lon0)
            pred_reg.append([lat, lon])
        pred_reg = torch.tensor(pred_reg, dtype=torch.float32)

        if self.gallery_emb.numel() == 0:
            pred = pred_reg
        else:
            q = self.proj(feat).float()
            q = F.normalize(q, dim=1)
            sims = q @ self.gallery_emb.float().T

            k = int(min(int(self.topk.item()), sims.shape[1]))
            vals, idx = torch.topk(sims, k=k, dim=1)
            w = torch.softmax(vals / float(self.tau.item()), dim=1)

            nn_latlon = self.gallery_latlon[idx]
            pred_knn = (w.unsqueeze(-1) * nn_latlon).sum(dim=1).cpu()

            a = float(self.alpha.item())
            pred = a * pred_reg + (1.0 - a) * pred_knn

        return pred.numpy().astype(np.float64)

    def forward(self, batch):
        return self.predict(batch)

def get_model():
    return Model()
