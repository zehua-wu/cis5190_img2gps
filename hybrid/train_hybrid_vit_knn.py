# Hybrid: ViT regression (meters) + supervised contrastive embedding + kNN retrieval fusion.

import os
import math
import argparse
import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.models as models

R_EARTH = 6371000.0
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def _pick_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for k in candidates:
        kk = k.lower()
        if kk in cols:
            return cols[kk]
    raise KeyError(f"Missing column. Need one of: {candidates}. Have: {list(df.columns)}")

def latlon_to_xy_m(lat, lon, lat0, lon0):
    lat_r = np.deg2rad(lat)
    lon_r = np.deg2rad(lon)
    lat0_r = np.deg2rad(lat0)
    lon0_r = np.deg2rad(lon0)
    x = R_EARTH * np.cos(lat0_r) * (lon_r - lon0_r)
    y = R_EARTH * (lat_r - lat0_r)
    return x, y

def xy_to_latlon(x, y, lat0, lon0):
    lat0_r = math.radians(lat0)
    lat = lat0 + (y / R_EARTH) * (180.0 / math.pi)
    lon = lon0 + (x / (R_EARTH * math.cos(lat0_r))) * (180.0 / math.pi)
    return lat, lon

def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2*np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return R_EARTH * c

def rmse_m(pred_latlon, gt_latlon):
    d = haversine_m(pred_latlon[:,0], pred_latlon[:,1], gt_latlon[:,0], gt_latlon[:,1])
    return float(np.sqrt(np.mean(d*d)))

class GPSDataset(Dataset):
    def __init__(self, df, img_root, lat0, lon0, train=True):
        self.df = df.reset_index(drop=True)
        self.img_root = img_root
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self.train = train

        self.c_img = _pick_col(self.df, ["image_path","path","file","filepath","image","file_name"])
        self.c_lat = _pick_col(self.df, ["lat","latitude"])
        self.c_lon = _pick_col(self.df, ["lon","longitude"])
        self.c_pid = None
        if any(c.lower() == "place_id" for c in self.df.columns):
            self.c_pid = _pick_col(self.df, ["place_id"])

    def __len__(self):
        return len(self.df)

    def _augment(self, im):
        if self.train:
            if np.random.rand() < 0.8:
                h, w = im.shape[:2]
                scale = np.random.uniform(0.75, 1.0)
                nh, nw = int(h*scale), int(w*scale)
                y0 = np.random.randint(0, h-nh+1) if h > nh else 0
                x0 = np.random.randint(0, w-nw+1) if w > nw else 0
                crop = im[y0:y0+nh, x0:x0+nw]
                im = cv2.resize(crop, (224,224), interpolation=cv2.INTER_LINEAR)
            if np.random.rand() < 0.8:
                b = np.random.uniform(0.85, 1.15)
                c = np.random.uniform(0.85, 1.15)
                im = np.clip((im - 0.5) * c + 0.5, 0, 1)
                im = np.clip(im * b, 0, 1)
        return im

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = str(row[self.c_img])
        if not os.path.isabs(p):
            p = os.path.join(self.img_root, p)
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Failed to read image: {p}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (224,224), interpolation=cv2.INTER_LINEAR)
        im = im.astype(np.float32)/255.0
        im = self._augment(im)

        im = (im - IMNET_MEAN) / IMNET_STD
        im = np.transpose(im, (2,0,1))
        x = torch.from_numpy(im)

        lat = float(row[self.c_lat]); lon = float(row[self.c_lon])
        gx, gy = latlon_to_xy_m(lat, lon, self.lat0, self.lon0)
        y = torch.tensor([gx, gy], dtype=torch.float32)

        pid = -1 if self.c_pid is None else int(row[self.c_pid])
        return x, y, torch.tensor(pid, dtype=torch.long), torch.tensor([lat, lon], dtype=torch.float32)

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.tau = temperature

    def forward(self, z, labels):
        B = z.shape[0]
        if B <= 1:
            return z.new_tensor(0.0)

        labels = labels.view(-1,1)
        mask = torch.eq(labels, labels.T).float()
        logits = (z @ z.T) / self.tau
        logits = logits - torch.max(logits, dim=1, keepdim=True).values
        exp_logits = torch.exp(logits) * (1 - torch.eye(B, device=z.device))
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        mask_pos = mask * (1 - torch.eye(B, device=z.device))
        denom = mask_pos.sum(dim=1)
        valid = denom > 0
        if valid.sum() == 0:
            return z.new_tensor(0.0)

        loss = -(mask_pos * log_prob).sum(dim=1) / (denom + 1e-12)
        return loss[valid].mean()

class HybridViT(nn.Module):
    def __init__(self, emb_dim=256, dropout=0.1):
        super().__init__()
        try:
            vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        except Exception as e:
            print(f"[WARN] Failed to load IMAGENET1K_V1 weights ({e}). Falling back to weights=None.")
            vit = models.vit_b_16(weights=None)

        hidden = vit.hidden_dim
        vit.heads = nn.Identity()
        self.backbone = vit

        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),# Hybrid: ViT regression (meters) + supervised contrastive embedding + kNN retrieval fusion.

import os
import math
import argparse
import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.models as models

R_EARTH = 6371000.0
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def _pick_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for k in candidates:
        kk = k.lower()
        if kk in cols:
            return cols[kk]
    raise KeyError(f"Missing column. Need one of: {candidates}. Have: {list(df.columns)}")

def latlon_to_xy_m(lat, lon, lat0, lon0):
    lat_r = np.deg2rad(lat)
    lon_r = np.deg2rad(lon)
    lat0_r = np.deg2rad(lat0)
    lon0_r = np.deg2rad(lon0)
    x = R_EARTH * np.cos(lat0_r) * (lon_r - lon0_r)
    y = R_EARTH * (lat_r - lat0_r)
    return x, y

def xy_to_latlon(x, y, lat0, lon0):
    lat0_r = math.radians(lat0)
    lat = lat0 + (y / R_EARTH) * (180.0 / math.pi)
    lon = lon0 + (x / (R_EARTH * math.cos(lat0_r))) * (180.0 / math.pi)
    return lat, lon

def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2*np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return R_EARTH * c

def rmse_m(pred_latlon, gt_latlon):
    d = haversine_m(pred_latlon[:,0], pred_latlon[:,1], gt_latlon[:,0], gt_latlon[:,1])
    return float(np.sqrt(np.mean(d*d)))

class GPSDataset(Dataset):
    def __init__(self, df, img_root, lat0, lon0, train=True):
        self.df = df.reset_index(drop=True)
        self.img_root = img_root
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self.train = train

        self.c_img = _pick_col(self.df, ["image_path","path","file","filepath","image","file_name"])
        self.c_lat = _pick_col(self.df, ["lat","latitude"])
        self.c_lon = _pick_col(self.df, ["lon","longitude"])
        self.c_pid = None
        if any(c.lower() == "place_id" for c in self.df.columns):
            self.c_pid = _pick_col(self.df, ["place_id"])

    def __len__(self):
        return len(self.df)

    def _augment(self, im):
        if self.train:
            if np.random.rand() < 0.8:
                h, w = im.shape[:2]
                scale = np.random.uniform(0.75, 1.0)
                nh, nw = int(h*scale), int(w*scale)
                y0 = np.random.randint(0, h-nh+1) if h > nh else 0
                x0 = np.random.randint(0, w-nw+1) if w > nw else 0
                crop = im[y0:y0+nh, x0:x0+nw]
                im = cv2.resize(crop, (224,224), interpolation=cv2.INTER_LINEAR)
            if np.random.rand() < 0.8:
                b = np.random.uniform(0.85, 1.15)
                c = np.random.uniform(0.85, 1.15)
                im = np.clip((im - 0.5) * c + 0.5, 0, 1)
                im = np.clip(im * b, 0, 1)
        return im

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = str(row[self.c_img])
        if not os.path.isabs(p):
            p = os.path.join(self.img_root, p)
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Failed to read image: {p}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (224,224), interpolation=cv2.INTER_LINEAR)
        im = im.astype(np.float32)/255.0
        im = self._augment(im)

        im = (im - IMNET_MEAN) / IMNET_STD
        im = np.transpose(im, (2,0,1))
        x = torch.from_numpy(im)

        lat = float(row[self.c_lat]); lon = float(row[self.c_lon])
        gx, gy = latlon_to_xy_m(lat, lon, self.lat0, self.lon0)
        y = torch.tensor([gx, gy], dtype=torch.float32)

        pid = -1 if self.c_pid is None else int(row[self.c_pid])
        return x, y, torch.tensor(pid, dtype=torch.long), torch.tensor([lat, lon], dtype=torch.float32)

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.tau = temperature

    def forward(self, z, labels):
        B = z.shape[0]
        if B <= 1:
            return z.new_tensor(0.0)

        labels = labels.view(-1,1)
        mask = torch.eq(labels, labels.T).float()
        logits = (z @ z.T) / self.tau
        logits = logits - torch.max(logits, dim=1, keepdim=True).values
        exp_logits = torch.exp(logits) * (1 - torch.eye(B, device=z.device))
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        mask_pos = mask * (1 - torch.eye(B, device=z.device))
        denom = mask_pos.sum(dim=1)
        valid = denom > 0
        if valid.sum() == 0:
            return z.new_tensor(0.0)

        loss = -(mask_pos * log_prob).sum(dim=1) / (denom + 1e-12)
        return loss[valid].mean()

class HybridViT(nn.Module):
    def __init__(self, emb_dim=256, dropout=0.1):
        super().__init__()
        try:
            vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        except Exception as e:
            print(f"[WARN] Failed to load IMAGENET1K_V1 weights ({e}). Falling back to weights=None.")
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

    def forward(self, x):
        feat = self.backbone(x)
        xy = self.regressor(feat)
        emb = self.proj(feat)
        emb = F.normalize(emb, dim=1)
        return xy, emb

def build_splits(df, seed=0, val_ratio=0.15):
    if any(c.lower() == "place_id" for c in df.columns):
        c_pid = _pick_col(df, ["place_id"])
        pids = df[c_pid].unique()
        rng = np.random.RandomState(seed)
        rng.shuffle(pids)
        n_val = max(1, int(len(pids) * val_ratio))
        val_pids = set(pids[:n_val])
        tr = df[~df[c_pid].isin(val_pids)].copy()
        va = df[df[c_pid].isin(val_pids)].copy()
    else:
        rng = np.random.RandomState(seed)
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_val = max(1, int(len(df) * val_ratio))
        va = df.iloc[idx[:n_val]].copy()
        tr = df.iloc[idx[n_val:]].copy()
    return tr, va

@torch.inference_mode()
def infer_latlon(model, x, lat0, lon0):
    xy, emb = model(x)
    xy = xy.cpu().numpy()
    pred = []
    for i in range(xy.shape[0]):
        lat, lon = xy_to_latlon(float(xy[i,0]), float(xy[i,1]), lat0, lon0)
        pred.append([lat, lon])
    return np.array(pred, dtype=np.float64), emb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=str, required=True)
    ap.add_argument("--img_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="out")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--emb_dim", type=int, default=256)
    ap.add_argument("--lambda_con", type=float, default=0.2)
    ap.add_argument("--freeze_epochs", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.07)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.train_csv)
    c_lat = _pick_col(df, ["lat","latitude"])
    c_lon = _pick_col(df, ["lon","longitude"])
    lat0 = float(df[c_lat].mean())
    lon0 = float(df[c_lon].mean())

    tr_df, va_df = build_splits(df, seed=args.seed, val_ratio=args.val_ratio)
    print(f"Train rows: {len(tr_df)} | Val rows: {len(va_df)} | lat0/lon0: {lat0:.6f},{lon0:.6f}")

    ds_tr = GPSDataset(tr_df, args.img_root, lat0, lon0, train=True)
    ds_va = GPSDataset(va_df, args.img_root, lat0, lon0, train=False)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridViT(emb_dim=args.emb_dim).to(device)

    model.lat0.data.fill_(lat0)
    model.lon0.data.fill_(lon0)
    model.alpha.data.fill_(args.alpha)
    model.topk.data.fill_(args.topk)
    model.tau.data.fill_(args.tau)

    reg_loss = nn.SmoothL1Loss(beta=10.0)
    con_loss = SupConLoss(temperature=args.tau)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best = 1e18
    for ep in range(1, args.epochs+1):
        model.train()

        if ep <= args.freeze_epochs:
            for p in model.backbone.parameters():
                p.requires_grad = False
            for p in list(model.regressor.parameters()) + list(model.proj.parameters()):
                p.requires_grad = True
        else:
            for p in model.backbone.parameters():
                p.requires_grad = True

        total = 0.0
        for x, y_xy, pid, _raw in dl_tr:
            x = x.to(device, non_blocking=True)
            y_xy = y_xy.to(device, non_blocking=True)
            pid = pid.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                pred_xy, z = model(x)
                loss_r = reg_loss(pred_xy, y_xy)
                loss_c = con_loss(z, pid) if (pid.min() >= 0) else z.new_tensor(0.0)
                loss = loss_r + args.lambda_con * loss_c

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach().cpu())
        sch.step()

        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for x, _y_xy, _pid, raw in dl_va:
                x = x.to(device, non_blocking=True)
                pred_latlon, _ = infer_latlon(model, x, lat0, lon0)
                preds.append(pred_latlon)
                gts.append(raw.numpy())
        preds = np.concatenate(preds, axis=0)
        gts = np.concatenate(gts, axis=0)
        val_rmse = rmse_m(preds, gts)

        print(f"[Epoch {ep:02d}] train_loss={total/len(dl_tr):.4f}  val_RMSE_m={val_rmse:.2f}")

        if val_rmse < best:
            best = val_rmse
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_model_raw.pt"))
            print("  saved:", os.path.join(args.out_dir, "best_model_raw.pt"))

    print("Best val RMSE (reg-only):", best)

    print("Building gallery...")
    best_path = os.path.join(args.out_dir, "best_model_raw.pt")
    sd = torch.load(best_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    ds_g = GPSDataset(tr_df, args.img_root, lat0, lon0, train=False)
    dl_g = DataLoader(ds_g, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_emb = []
    all_latlon = []
    with torch.no_grad():
        for x, _y_xy, _pid, raw in dl_g:
            x = x.to(device, non_blocking=True)
            _xy, z = model(x)
            z = z.detach().cpu().float()
            z = F.normalize(z, dim=1)
            all_emb.append(z)
            all_latlon.append(raw.float())
    all_emb = torch.cat(all_emb, dim=0)
    all_latlon = torch.cat(all_latlon, dim=0)

    model.gallery_emb = all_emb.to(torch.float16)
    model.gallery_latlon = all_latlon.to(torch.float32)

    out_pt = os.path.join(args.out_dir, "model.pt")
    torch.save(model.state_dict(), out_pt)
    print("Saved submission-ready state_dict:", out_pt)
    print("Gallery:", tuple(model.gallery_emb.shape), model.gallery_emb.dtype, "|", tuple(model.gallery_latlon.shape))

if __name__ == "__main__":
    main()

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

    def forward(self, x):
        feat = self.backbone(x)
        xy = self.regressor(feat)
        emb = self.proj(feat)
        emb = F.normalize(emb, dim=1)
        return xy, emb

def build_splits(df, seed=0, val_ratio=0.15):
    if any(c.lower() == "place_id" for c in df.columns):
        c_pid = _pick_col(df, ["place_id"])
        pids = df[c_pid].unique()
        rng = np.random.RandomState(seed)
        rng.shuffle(pids)
        n_val = max(1, int(len(pids) * val_ratio))
        val_pids = set(pids[:n_val])
        tr = df[~df[c_pid].isin(val_pids)].copy()
        va = df[df[c_pid].isin(val_pids)].copy()
    else:
        rng = np.random.RandomState(seed)
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_val = max(1, int(len(df) * val_ratio))
        va = df.iloc[idx[:n_val]].copy()
        tr = df.iloc[idx[n_val:]].copy()
    return tr, va

@torch.inference_mode()
def infer_latlon(model, x, lat0, lon0):
    xy, emb = model(x)
    xy = xy.cpu().numpy()
    pred = []
    for i in range(xy.shape[0]):
        lat, lon = xy_to_latlon(float(xy[i,0]), float(xy[i,1]), lat0, lon0)
        pred.append([lat, lon])
    return np.array(pred, dtype=np.float64), emb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=str, required=True)
    ap.add_argument("--img_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="out")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--emb_dim", type=int, default=256)
    ap.add_argument("--lambda_con", type=float, default=0.2)
    ap.add_argument("--freeze_epochs", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.07)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.train_csv)
    c_lat = _pick_col(df, ["lat","latitude"])
    c_lon = _pick_col(df, ["lon","longitude"])
    lat0 = float(df[c_lat].mean())
    lon0 = float(df[c_lon].mean())

    tr_df, va_df = build_splits(df, seed=args.seed, val_ratio=args.val_ratio)
    print(f"Train rows: {len(tr_df)} | Val rows: {len(va_df)} | lat0/lon0: {lat0:.6f},{lon0:.6f}")

    ds_tr = GPSDataset(tr_df, args.img_root, lat0, lon0, train=True)
    ds_va = GPSDataset(va_df, args.img_root, lat0, lon0, train=False)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridViT(emb_dim=args.emb_dim).to(device)

    model.lat0.data.fill_(lat0)
    model.lon0.data.fill_(lon0)
    model.alpha.data.fill_(args.alpha)
    model.topk.data.fill_(args.topk)
    model.tau.data.fill_(args.tau)

    reg_loss = nn.SmoothL1Loss(beta=10.0)
    con_loss = SupConLoss(temperature=args.tau)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best = 1e18
    for ep in range(1, args.epochs+1):
        model.train()

        if ep <= args.freeze_epochs:
            for p in model.backbone.parameters():
                p.requires_grad = False
            for p in list(model.regressor.parameters()) + list(model.proj.parameters()):
                p.requires_grad = True
        else:
            for p in model.backbone.parameters():
                p.requires_grad = True

        total = 0.0
        for x, y_xy, pid, _raw in dl_tr:
            x = x.to(device, non_blocking=True)
            y_xy = y_xy.to(device, non_blocking=True)
            pid = pid.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                pred_xy, z = model(x)
                loss_r = reg_loss(pred_xy, y_xy)
                loss_c = con_loss(z, pid) if (pid.min() >= 0) else z.new_tensor(0.0)
                loss = loss_r + args.lambda_con * loss_c

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach().cpu())
        sch.step()

        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for x, _y_xy, _pid, raw in dl_va:
                x = x.to(device, non_blocking=True)
                pred_latlon, _ = infer_latlon(model, x, lat0, lon0)
                preds.append(pred_latlon)
                gts.append(raw.numpy())
        preds = np.concatenate(preds, axis=0)
        gts = np.concatenate(gts, axis=0)
        val_rmse = rmse_m(preds, gts)

        print(f"[Epoch {ep:02d}] train_loss={total/len(dl_tr):.4f}  val_RMSE_m={val_rmse:.2f}")

        if val_rmse < best:
            best = val_rmse
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_model_raw.pt"))
            print("  saved:", os.path.join(args.out_dir, "best_model_raw.pt"))

    print("Best val RMSE (reg-only):", best)

    print("Building gallery...")
    best_path = os.path.join(args.out_dir, "best_model_raw.pt")
    sd = torch.load(best_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    ds_g = GPSDataset(tr_df, args.img_root, lat0, lon0, train=False)
    dl_g = DataLoader(ds_g, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_emb = []
    all_latlon = []
    with torch.no_grad():
        for x, _y_xy, _pid, raw in dl_g:
            x = x.to(device, non_blocking=True)
            _xy, z = model(x)
            z = z.detach().cpu().float()
            z = F.normalize(z, dim=1)
            all_emb.append(z)
            all_latlon.append(raw.float())
    all_emb = torch.cat(all_emb, dim=0)
    all_latlon = torch.cat(all_latlon, dim=0)

    model.gallery_emb = all_emb.to(torch.float16)
    model.gallery_latlon = all_latlon.to(torch.float32)

    out_pt = os.path.join(args.out_dir, "model.pt")
    torch.save(model.state_dict(), out_pt)
    print("Saved submission-ready state_dict:", out_pt)
    print("Gallery:", tuple(model.gallery_emb.shape), model.gallery_emb.dtype, "|", tuple(model.gallery_latlon.shape))

if __name__ == "__main__":
    main()
