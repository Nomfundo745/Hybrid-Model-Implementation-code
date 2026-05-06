"""
FUSION_final3_train.py — low-SNR hardened fusion
(Training + saving artifacts for MATLAB export)

This script:
 - trains model on CORE SYNTHETIC DATA only
 - validates on REAL TRACES primarily
 - picks best AUC checkpoint and writes fusion_cnn_mlp_best.pt
 - saves the StandardScaler (scaler.joblib)
 - also saves python_scaler.mat with scaler_mu / scaler_sigma
 - also exports ONNX (fusion_runtime.onnx)
 - runs dashboard + Pd/Pfa prints

After this finishes, you can run export_fusion_for_matlab.py later
without retraining.
"""

import os, copy, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, roc_curve, auc
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

import joblib           # <<< NEW >>>
import scipy.io as sio  # <<< NEW >>>

# ---------- Loader ----------
from mmwave_loader_unified import load_mmwave_dataset, MmWaveFusionDataset

# ---------- Config ----------
SEED, UNKNOWN_SNR = 42, 1e9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = torch.cuda.is_available()
PIN_MEMORY = USE_CUDA
NUM_WORKERS = 0 if os.name == "nt" else (2 if not USE_CUDA else min(4, os.cpu_count() or 2))

MAT_PATH     = r"C:\Users\NOMFUNDO\Documents\MATLAB\Project2\mmWaveDataset_Balanced_DWPT_fromUnified_FULL.mat"
VAL_FRACTION = 0.20

BATCH_SIZE   = 64
NUM_EPOCHS   = 30
MAX_LR       = 7e-4
WEIGHT_DECAY = 1e-3
CLIP_NORM    = 1.0
SOFT_EPS     = 0.05

RUN_GNN      = True
FAST_MODE    = True
GRAPH_MAX_N  = 3000
PCA_DIM      = 64
KNN_K        = 12
GNN_EPOCHS   = 80
GNN_PATIENCE = 12

SNR_BINS = [(-np.inf,-5.0), (-5.0,0.0), (0.0,5.0), (5.0,np.inf)]
ALPHA_BY_BIN = {(-np.inf,-5.0):0.15, (-5.0,0.0):0.12, (0.0,5.0):0.10, (5.0,np.inf):0.10}

SAVE_FUSION        = "fusion_cnn_mlp_best.pt"
SAVE_DASHSHOT      = "realtime_dashboard_lastframe.png"
SAVE_SCALER        = "scaler.joblib"          # <<< NEW >>>
SAVE_SCALER_MAT    = "python_scaler.mat"      # <<< NEW >>>
SAVE_ONNX          = "fusion_runtime.onnx"    # <<< NEW >>>

np.random.seed(SEED); torch.manual_seed(SEED)
if USE_CUDA: torch.cuda.manual_seed_all(SEED)

# ---------- Helpers ----------
def known_snr_mask(s):
    s = np.asarray(s, float)
    return np.isfinite(s) & (np.abs(s) < 1e8)

def snr_bin_edges():
    return np.array([-np.inf, -5.0, 0.0, 5.0, np.inf], float)

def snr_bucketize(s):
    sb = np.asarray(s, float).copy()
    sb[~np.isfinite(sb)] = -1e9
    sb[np.abs(sb) >= 1e8] = -1e9
    return np.digitize(sb, snr_bin_edges())

def fc_bucketize(f):
    q = np.quantile(f, [0, .25, .5, .75, 1.0], method="nearest")
    q = np.unique(q)
    if len(q) < 2:
        q = np.array([np.min(f)-1, np.max(f)+1])
    return np.digitize(f, q)

def mask_tf(img, T=1, F=1, t_frac=0.06, f_frac=0.06):
    x = img.clone(); _, H, W = x.shape
    import random
    for _ in range(T):
        tw = max(1, int(t_frac*W*random.random())); t0 = random.randint(0, max(0,W-tw))
        x[:, :, t0:t0+tw] = 0
    for _ in range(F):
        fw = max(1, int(f_frac*H*random.random())); f0 = random.randint(0, max(0,H-fw))
        x[:, f0:f0+fw, :] = 0
    return x

def low_snr_aug(img, feat, p=0.35):
    if torch.rand(()) >= p: return img, feat
    scale = torch.empty(1).uniform_(0.55, 0.85).item()
    img2 = img * scale
    img2 = mask_tf(img2, T=2, F=2, t_frac=0.10, f_frac=0.10)
    if feat is not None:
        feat2 = feat + 0.01*torch.randn_like(feat)
    else:
        feat2 = feat
    return img2, feat2

def bce_soft_logits(logits, targets, eps=0.05, pos_weight=None, sample_weight=None):
    soft = targets*(1.0-eps) + 0.5*eps
    loss = F.binary_cross_entropy_with_logits(logits, soft, pos_weight=pos_weight, reduction="none")
    if sample_weight is not None:
        loss = loss * sample_weight
    return loss.mean()

def _unpack(batch):
    assert isinstance(batch,(list,tuple)) and len(batch)>=3
    return batch[0], batch[1], batch[2]

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_logits, all_targets = [], []
    total_loss, total_n = 0.0, 0
    bce = nn.BCEWithLogitsLoss(reduction="sum")
    for batch in loader:
        xi, xf, yb = _unpack(batch)
        xi, xf, yb = xi.to(DEVICE), xf.to(DEVICE), yb.to(DEVICE).float()
        z = model(xi, xf)
        total_loss += bce(z, yb).item(); total_n += yb.numel()
        all_logits.append(z.detach().cpu()); all_targets.append(yb.detach().cpu())
    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = 1/(1+np.exp(-logits)); preds = (probs>=0.5).astype(int)
    try: A = roc_auc_score(targets, probs)
    except Exception: A = float("nan")
    return total_loss/max(1,total_n), A, f1_score(targets,preds), accuracy_score(targets,preds)

# ---------- Model ----------
class SEBlock(nn.Module):
    def __init__(self,c,r=8):
        super().__init__()
        self.avg=nn.AdaptiveAvgPool2d(1)
        self.fc=nn.Sequential(nn.Linear(c,c//r),nn.ReLU(),nn.Linear(c//r,c),nn.Sigmoid())
    def forward(self,x):
        b,c,_,_=x.shape
        w=self.fc(self.avg(x).view(b,c)).view(b,c,1,1); return x*w

class CNNBranch(nn.Module):
    def __init__(self,out_dim=192,p_drop=0.2):
        super().__init__()
        self.stem  = nn.Sequential(nn.Conv2d(1,32,7,padding=3),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2))
        self.l1    = nn.Sequential(nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),SEBlock(64))
        self.l2    = nn.Sequential(nn.Conv2d(64,96,3,padding=1),nn.BatchNorm2d(96),nn.ReLU(),SEBlock(96))
        self.head  = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(p_drop),nn.Linear(96,out_dim))
    def forward(self,x): x=self.stem(x); x=self.l1(x); x=self.l2(x); return self.head(x)
    def forward_features(self,x): return self.forward(x)

class MLPBranch(nn.Module):
    def __init__(self,feat_dim=14,out_dim=96,p_drop=0.1):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(feat_dim,128),nn.ReLU(),nn.Dropout(p_drop),
                               nn.Linear(128,out_dim),nn.ReLU())
    def forward(self,x): return self.net(x.view(x.size(0),-1))

class FusionBinaryModel(nn.Module):
    def __init__(self,feat_dim=14,cnn_out=192,mlp_out=96,p_drop=0.3):
        super().__init__()
        self.cnn=CNNBranch(cnn_out); self.mlp=MLPBranch(feat_dim,mlp_out)
        self.cls=nn.Sequential(nn.Linear(cnn_out+mlp_out,192),nn.ReLU(),nn.Dropout(p_drop),nn.Linear(192,1))
        with torch.no_grad(): self.cls[-1].bias.zero_()
    def forward(self,xi,xf):
        c=self.cnn(xi); f=self.mlp(xf); return self.cls(torch.cat([c,f],1)).squeeze(-1)

# ---------- Data builder ----------
def build_group_split_loaders(mat_path=MAT_PATH, batch_size=BATCH_SIZE, val_fraction=VAL_FRACTION):
    X_img, X_feat, y, fc, snr, src, _, _, _ = load_mmwave_dataset(
        mat_path, batch_size=batch_size, val_ratio=0.2, shuffle_train=True
    )

    # drop ModIndex (last col)
    if X_feat.shape[1]==15:
        X_feat = X_feat[:,:-1]

    ds = MmWaveFusionDataset(X_img, X_feat.copy(), y.astype(np.int64),
                             fc.astype(np.float32), snr.astype(np.float32), src)
    
    # Identify real vs synthetic sources
    # Assuming 'real' in source name indicates real traces
    src_array = np.array(src)
    
    # Find indices for real traces (validation) and synthetic data (training)
    real_mask = np.array(['real' in str(s).lower() for s in src_array])
    synthetic_mask = ~real_mask
    
    real_indices = np.where(real_mask)[0]
    synthetic_indices = np.where(synthetic_mask)[0]
    
    # If no real traces found, fall back to original split
    if len(real_indices) == 0:
        print("[Split] No real traces found - falling back to original split")
        N = len(ds)
        # split grouped or stratified
        ug, cnt = np.unique(src_array, return_counts=True)
        if len(ug) >= 2:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=SEED)
            train_idx, val_idx = next(gss.split(np.zeros(N), y, src_array))
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=SEED)
            (train_idx, val_idx), = sss.split(np.zeros_like(y), y)
    else:
        # Use synthetic data for training, real traces for validation
        train_idx = synthetic_indices
        val_idx = real_indices
        
        # If we need more validation data, we can add some synthetic data
        min_val_size = int(val_fraction * len(ds))
        if len(val_idx) < min_val_size:
            additional_needed = min_val_size - len(val_idx)
            # Take some synthetic data for validation
            additional_synthetic = np.random.choice(
                synthetic_indices, 
                size=min(additional_needed, len(synthetic_indices)),
                replace=False
            )
            train_idx = np.setdiff1d(synthetic_indices, additional_synthetic)
            val_idx = np.concatenate([real_indices, additional_synthetic])
        
        print(f"[Split] Core synthetic data for training: {len(train_idx)} samples")
        print(f"[Split] Real traces for validation: {len(real_indices)} real + {len(val_idx)-len(real_indices)} synthetic = {len(val_idx)} total")

    # Standardize features TRAIN-ONLY
    scaler = StandardScaler().fit(X_feat[train_idx])
    Xz = scaler.transform(X_feat).astype(np.float32)

    # tensors
    t_img  = torch.tensor(X_img, dtype=torch.float32)
    t_feat = torch.tensor(Xz,    dtype=torch.float32)
    t_lab  = torch.tensor(y.astype(np.int64), dtype=torch.float32)

    # train dataset with extra low-SNR augmentation
    class TrainDS(TensorDataset):
        def __getitem__(self, i):
            xi, xf, yl = super().__getitem__(i)
            xi = mask_tf(xi)
            xi, xf = low_snr_aug(xi, xf, p=0.35)
            return xi, xf, yl

    train_ds = TrainDS(t_img[train_idx], t_feat[train_idx], t_lab[train_idx])
    val_ds   = TensorDataset(t_img[val_idx], t_feat[val_idx], t_lab[val_idx])

    # ----- Weighted sampler emphasis on low SNR etc. -----
    y_tr   = y[train_idx]
    snr_tr = snr[train_idx]
    fc_tr  = fc[train_idx]
    src_tr = np.asarray(src)[train_idx].astype(str)

    kb = snr_bucketize(snr_tr)
    fb = fc_bucketize(fc_tr)

    from collections import Counter
    keys = list(zip(y_tr.tolist(), kb.tolist(), fb.tolist(), src_tr.tolist()))
    cnt  = Counter(keys)
    w_key= {k: 1.0/v for k,v in cnt.items()}
    w = np.array([w_key[k] for k in keys], float)

    snr_clip = np.clip(snr_tr, -30, 20)
    strong_boost = np.where(snr_clip<=-5.0, 2.6, 1.0)
    mild_boost   = np.where((snr_clip>-5.0)&(snr_clip<0.0), 1.7, 1.0)
    unknown_boost= np.where(~known_snr_mask(snr_tr), 1.25, 1.0)
    w = w*strong_boost*mild_boost*unknown_boost
    w /= w.mean(); w = np.clip(w, 0.25, 10.0)

    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float32),
                                    num_samples=len(train_idx),
                                    replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              pin_memory=PIN_MEMORY, num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              pin_memory=PIN_MEMORY, num_workers=NUM_WORKERS)

    payload = dict(
        X_img=X_img,
        X_feat_z=Xz,
        y=y.astype(np.int64),
        fc=fc.astype(float),
        snr=snr.astype(float),
        src=np.array(src),
        train_idx=train_idx,
        val_idx=val_idx,
        scaler=scaler,
        split_mode=("real_vs_synthetic" if len(real_indices) > 0 else "fallback"),
        real_indices=real_indices,
        synthetic_indices=synthetic_indices
    )
    return train_loader, val_loader, payload

# ---------- Train ----------
def train_fusion():
    train_loader, val_loader, P = build_group_split_loaders()
    feat_dim = P["X_feat_z"].shape[1]
    model = FusionBinaryModel(feat_dim=feat_dim).to(DEVICE)

    y_tr = P["y"][P["train_idx"]]
    pos_weight = torch.tensor(
        float((y_tr==0).sum())/max((y_tr==1).sum(),1),
        device=DEVICE
    )

    opt   = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    steps = max(1, len(train_loader))
    sched = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=MAX_LR, steps_per_epoch=steps,
        epochs=NUM_EPOCHS, pct_start=0.2,
        div_factor=30.0, final_div_factor=120.0
    )

    best_auc, best_state = -1.0, None
    for ep in range(1, NUM_EPOCHS+1):
        model.train()
        run, seen = 0.0, 0
        for b, batch in enumerate(train_loader):
            xi, xf, yb = _unpack(batch)
            xi, xf, yb = xi.to(DEVICE), xf.to(DEVICE), yb.to(DEVICE).float()

            # focal-style modulation for hard examples
            p = torch.sigmoid(model(xi, xf)).detach()
            focal = (1 - torch.where(yb>0.5, p, 1-p)).pow(1.5)

            opt.zero_grad(set_to_none=True)
            z = model(xi, xf)
            loss = bce_soft_logits(
                z, yb, eps=SOFT_EPS,
                pos_weight=pos_weight,
                sample_weight=focal
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step(); sched.step()
            run += loss.item()*xi.size(0); seen += xi.size(0)

        tr_loss = run/max(1,seen)
        vl, va, vf, vacc = evaluate(model, val_loader)
        print(f"[Train] {ep:02d}/{NUM_EPOCHS} | loss={tr_loss:.4f} | "
              f"val_loss={vl:.4f} | AUC={va:.4f} | F1={vf:.4f} | ACC={vacc:.4f}")

        if (not np.isnan(va)) and (va > best_auc + 1e-6):
            best_auc = va
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"epoch": ep, "model_state": best_state, "auc": best_auc}, SAVE_FUSION)

    # load best back in
    if best_state is not None:
        model.load_state_dict(best_state)
        vl, va, vf, vacc = evaluate(model, val_loader)
        print(f"✅ Best (AUC={va:.4f}) | F1={vf:.4f} | ACC={vacc:.4f}")
    else:
        print("⚠️ Using last epoch weights.")

    return model, P, val_loader

# ---------- Temp scaling ----------
class _Temp(nn.Module):
    def __init__(self): super().__init__(); self.t = nn.Parameter(torch.ones(()))
    def forward(self, z): return z / self.t.clamp(min=1e-3)

@torch.no_grad()
def _collect_logits_with_snr(model, loader):
    L,Y=[],[]
    for batch in loader:
        xi, xf, yb = _unpack(batch)
        z = model(xi.to(DEVICE), xf.to(DEVICE))
        L.append(z.cpu()); Y.append(yb)
    return torch.cat(L), torch.cat(Y).float()

def calibrate_temperature_per_bin(model, val_loader, snr_val):
    logits, y = _collect_logits_with_snr(model, val_loader)
    logits = logits.numpy(); y = y.numpy()
    snr_val = np.asarray(snr_val)

    def fit_T(mask):
        if not mask.any(): return 1.0
        z = torch.tensor(logits[mask], dtype=torch.float32, device=DEVICE)
        t = torch.tensor(y[mask],     dtype=torch.float32, device=DEVICE)
        T = _Temp().to(DEVICE); optT = torch.optim.Adam(T.parameters(), lr=0.05)
        for _ in range(120):
            optT.zero_grad()
            loss = F.binary_cross_entropy_with_logits(T(z), t)
            loss.backward(); optT.step()
        return float(T.t.item())

    Ts = {}
    mk_known = known_snr_mask(snr_val)
    for lo,hi in SNR_BINS:
        m = mk_known & (snr_val>=lo) & (snr_val<hi)
        Ts[(lo,hi)] = fit_T(m)

    Ts["global"] = fit_T(np.ones_like(snr_val, bool))
    print("🔥 Temperatures by SNR bin:",
          {k:round(v,3) for k,v in Ts.items()})

    def cal_fn(z, snr_batch):
        z = z.detach().cpu().numpy()
        sb = np.asarray(snr_batch)
        out = np.empty_like(z, float)
        for i in range(z.shape[0]):
            if known_snr_mask([sb[i]])[0]:
                for lo,hi in SNR_BINS:
                    if lo <= sb[i] < hi:
                        out[i] = 1/(1+np.exp(-z[i]/Ts[(lo,hi)])); break
            else:
                out[i] = 1/(1+np.exp(-z[i]/Ts["global"] ))
        return out
    return cal_fn

# ---------- GNN ----------
def run_gnn_fast(model, P):
    try:
        from torch_geometric.data import Data
        from torch_geometric.nn import GATv2Conv
    except Exception as e:
        print("⚠️ torch_geometric not available; skipping GNN. Error:", e)
        return None
    X_img = P["X_img"]; X_feat_z = P["X_feat_z"]; y = P["y"]; fc = P["fc"]; snr = P["snr"]

    model.eval(); feats=[]; B=256
    with torch.no_grad():
        for i in range(0,len(y),B):
            xb=torch.tensor(X_img[i:i+B],dtype=torch.float32,device=DEVICE)
            feats.append(model.cnn.forward_features(xb).cpu().numpy())
    X_embed=np.concatenate(feats,0).astype(np.float32)

    fc_bins=np.digitize(fc, np.quantile(fc,[0,.25,.5,.75,1], method="nearest"))
    meta=np.stack([snr.astype(np.float32)/10.0,
                   np.sin(2*np.pi*fc_bins/8.0).astype(np.float32),
                   np.cos(2*np.pi*fc_bins/8.0).astype(np.float32)],1)

    X_fused=np.concatenate([X_embed,X_feat_z.astype(np.float32),meta],1)

    idx=np.arange(len(y))
    if FAST_MODE and len(y)>GRAPH_MAX_N:
        pos=np.where(y==1)[0]; neg=np.where(y==0)[0]
        mpos=GRAPH_MAX_N//2; mneg=GRAPH_MAX_N-mpos
        rng=np.random.default_rng(SEED)
        idx=np.concatenate([
            rng.choice(pos, size=min(mpos,len(pos)), replace=False),
            rng.choice(neg, size=min(mneg,len(neg)), replace=False)
        ])
        idx.sort()

    Xg,yg=X_fused[idx],y[idx]

    sc=StandardScaler().fit(Xg); Xg=sc.transform(Xg).astype(np.float32)
    pca=PCA(n_components=min(PCA_DIM,Xg.shape[1]),whiten=True,random_state=SEED)
    Xg=pca.fit_transform(Xg).astype(np.float32)

    from sklearn.neighbors import NearestNeighbors
    nnr=NearestNeighbors(n_neighbors=min(KNN_K+1,len(Xg))).fit(Xg)
    _,neigh=nnr.kneighbors(Xg); neigh=neigh[:,1:]

    src=np.repeat(np.arange(len(Xg)), neigh.shape[1]); dst=neigh.reshape(-1)
    edge_index=np.vstack([src,dst]).astype(np.int64)

    class GAT(nn.Module):
        def __init__(self,inn,hid,out,drop=0.2,heads=4,concat=True):
            super().__init__()
            from torch_geometric.nn import GATv2Conv
            self.g1=GATv2Conv(inn,hid,heads=heads,dropout=drop,concat=concat)
            out_in=hid*heads if concat else hid
            self.g2=GATv2Conv(out_in,out,heads=1,dropout=drop,concat=False)
        def forward(self,x,ei): return self.g2(F.elu(self.g1(x,ei)),ei)

    data=Data(
        x=torch.from_numpy(Xg).to(DEVICE),
        edge_index=torch.from_numpy(edge_index).long().to(DEVICE)
    )

    g=GAT(Xg.shape[1],128,2).to(DEVICE)
    opt=optim.Adam(g.parameters(),lr=1e-2,weight_decay=5e-4)

    y_t=torch.from_numpy(yg).long().to(DEVICE)
    best,wait,st=1e9,0,None
    for ep in range(1,GNN_EPOCHS+1):
        g.train(); opt.zero_grad(); log=g(data.x,data.edge_index); loss=F.cross_entropy(log,y_t)
        loss.backward(); opt.step(); v=float(loss.detach().item())
        if v+1e-6<best:
            best,wait,st=v,0,{k:v.detach().cpu() for k,v in g.state_dict().items()}
        else:
            wait+=1
            if wait>=GNN_PATIENCE: break
    if st: g.load_state_dict(st)

    with torch.no_grad():
        yhat=torch.softmax(g(data.x,data.edge_index),1).argmax(1).cpu().numpy()

    from sklearn.metrics import accuracy_score, f1_score
    print(f"[GNN-FAST] Subset={len(yg)}  Accuracy={accuracy_score(yg,yhat):.4f}  F1={f1_score(yg,yhat):.4f}")
    return True

# ---------- NP threshold stats ----------
def np_select_threshold(yb, pb, alpha):
    fpr,tpr,thr = roc_curve(yb, pb)
    ok = np.where(fpr<=alpha)[0]
    idx = ok[-1] if ok.size else int(np.argmin(np.abs(fpr-alpha)))
    return float(thr[idx]), float(tpr[idx]), float(fpr[idx])

def eval_by_snr_np(y,p,snr):
    mk = known_snr_mask(snr)
    y, p, snr = y[mk].astype(int), p[mk].astype(float), snr[mk].astype(float)
    out=[]
    for lo,hi in SNR_BINS:
        m=(snr>=lo)&(snr<hi)
        if not m.any(): continue
        yb, pb = y[m], p[m]
        aucv = roc_auc_score(yb,pb) if len(np.unique(yb))==2 else np.nan
        alpha = ALPHA_BY_BIN[(lo,hi)]
        thr, pd, pfa = np_select_threshold(yb,pb,alpha)
        f1v = f1_score(yb,(pb>=thr).astype(int))
        print(f"{'fusion_np':>10} [{lo:>5.1f},{hi:>5.1f}) | N={int(m.sum()):>5} | "
              f"AUC={aucv:.4f} | Thr_NP={thr:.4f} | Pd={pd:.4f} | "
              f"Pfa={pfa:.4f} | Pmiss={1-pd:.4f} | F1={f1v:.4f}")
        out.append(((lo,hi),thr))
    return dict(out)

# ---------- Dashboard ----------
def realtime_dashboard(model, P, sigmoid_cal):
    X_img, X_feat, y = P["X_img"], P["X_feat_z"], P["y"]
    fc, snr = P["fc"], P["snr"]

    order = np.arange(len(y))
    X_img, X_feat, y, fc, snr = X_img[order], X_feat[order], y[order], fc[order], snr[order]
    uniq_fc = np.unique(fc); fc_row = {f:i for i,f in enumerate(uniq_fc)}

    OCC_W = 256; BATCH = 64
    occ = np.zeros((len(uniq_fc), OCC_W), float); tcol=0

    plt.ion(); fig=plt.figure(figsize=(12,8))
    ax_occ=plt.subplot(2,2,1)
    im=ax_occ.imshow(occ, aspect='auto', origin='lower',
                     extent=[0,OCC_W, uniq_fc[0]/1e9, uniq_fc[-1]/1e9])
    ax_occ.set_title("Spectrum Occupancy (NP thresholds) — P(PU=1)")
    ax_occ.set_xlabel("Time (steps)"); ax_occ.set_ylabel("fc (GHz)")
    cb=plt.colorbar(im,ax=ax_occ,fraction=0.046,pad=0.02); cb.set_label("Probability")

    ax_roc=plt.subplot(2,2,2); ax_roc.plot([0,1],[0,1],'--',lw=1,color='gray')
    roc_line,=ax_roc.plot([],[],lw=2); ax_roc.set_xlim(0,1); ax_roc.set_ylim(0,1)
    ax_roc.set_title("ROC (grows online)"); ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
    auc_txt=ax_roc.text(0.60,0.05,"AUC: –",fontsize=10)

    ax_stats=plt.subplot(2,2,3); stats=ax_stats.text(0.02,0.96,"",va='top',fontsize=11); ax_stats.axis('off')
    ax_gnn=plt.subplot(2,2,4); ax_gnn.set_title("GNN Inference Graph (FAST subset)"); ax_gnn.axis('off')

    # full calibrated probs to fit NP thresholds
    model.eval(); probs_full=[]
    with torch.no_grad():
        for i in range(0,len(y),256):
            xi=torch.tensor(X_img[i:i+256],dtype=torch.float32,device=DEVICE)
            xf=torch.tensor(X_feat[i:i+256],dtype=torch.float32,device=DEVICE)
            z=model(xi,xf)
            probs_full.append(sigmoid_cal(z, snr[i:i+256]))
    probs_full=np.concatenate(probs_full,0)
    thr_map=eval_by_snr_np(y.astype(int), probs_full, snr)

    mk = known_snr_mask(snr)
    mean_snr = float(np.mean(snr[mk])) if mk.any() else float("nan")

    all_probs=[]; all_labels=[]
    for s in range(0,len(y),BATCH):
        xi=torch.tensor(X_img[s:s+BATCH],dtype=torch.float32,device=DEVICE)
        xf=torch.tensor(X_feat[s:s+BATCH],dtype=torch.float32,device=DEVICE)
        with torch.no_grad():
            z=model(xi,xf); p=sigmoid_cal(z, snr[s:s+BATCH])
        for i,pr in enumerate(p):
            r=fc_row[fc[s+i]]; occ[r,tcol]=pr
        tcol=(tcol+1)%OCC_W; im.set_data(occ); ax_occ.set_xlim(0,OCC_W)

        all_probs.extend(p.tolist()); all_labels.extend(y[s:s+BATCH].tolist())
        if len(np.unique(all_labels))==2:
            fpr,tpr,_=roc_curve(all_labels,all_probs)
            roc_line.set_data(fpr,tpr); auc_txt.set_text(f"AUC: {auc(fpr,tpr):.3f}")

        def thr_for(v):
            if not known_snr_mask([v])[0]: return 0.5
            for k in SNR_BINS:
                lo,hi=k
                if lo<=v<hi: return thr_map.get(k,0.5)
            return 0.5

        thr_vec=np.array([thr_for(v) for v in snr[:len(all_probs)]])
        yhat=(np.array(all_probs)>=thr_vec).astype(int); yt=np.array(all_labels).astype(int)
        tp=np.sum((yt==1)&(yhat==1)); fp=np.sum((yt==0)&(yhat==1))
        fn=np.sum((yt==1)&(yhat==0)); tn=np.sum((yt==0)&(yhat==0))
        Pd=tp/(tp+fn+1e-9); Pfa=fp/(fp+tn+1e-9); Pmiss=1-Pd
        stats.set_text("\n".join([
            f"Samples processed: {len(all_labels)}",
            f"Pd  (Detection) : {Pd:.3f}",
            f"Pfa (FalseAlarm): {Pfa:.3f}",
            f"Pmiss           : {Pmiss:.3f}",
            f"Mean SNR (known only): {mean_snr:.2f} dB"
        ]))
        plt.pause(0.05)
        if plt.get_fignums()==[]: break
    plt.ioff(); plt.savefig(SAVE_DASHSHOT,dpi=200)
    print(f"✅ Realtime dashboard saved: {SAVE_DASHSHOT}")

# ---------- MAIN ----------
if __name__ == "__main__":
    # 1. Train the model on CORE SYNTHETIC data, validate on REAL TRACES
    model, payload, val_loader = train_fusion()

    # 2. Save scaler artifacts for MATLAB   <<< NEW >>>
    joblib.dump(payload["scaler"], SAVE_SCALER)
    print("✅ Saved", SAVE_SCALER)

    mu  = payload["scaler"].mean_.astype(np.float32)
    sig = payload["scaler"].scale_.astype(np.float32)
    sio.savemat(SAVE_SCALER_MAT, {
        "scaler_mu":   mu,
        "scaler_sigma": sig
    })
    print("✅ Saved", SAVE_SCALER_MAT)

    # 3. Build a fresh model with best weights and export ONNX   <<< NEW >>>
    ckpt = torch.load(SAVE_FUSION, map_location="cpu")
    best_state = ckpt["model_state"]
    feat_dim = payload["X_feat_z"].shape[1]  # should be 14

    model_export = FusionBinaryModel(feat_dim=feat_dim)
    model_export.load_state_dict(best_state)
    model_export.eval()

    dummy_img  = torch.randn(1,1,64,64)
    dummy_feat = torch.randn(1,feat_dim)

    try:
        import onnx  # just to make sure it's installed
        torch.onnx.export(
            model_export,
            (dummy_img, dummy_feat),
            SAVE_ONNX,
            input_names=["img","feat14"],
            output_names=["logit"],
            dynamic_axes={
                "img":    {0: "N"},
                "feat14": {0: "N"},
                "logit":  {0: "N"}
            },
            opset_version=17
        )
        print("✅ Exported", SAVE_ONNX)
    except ModuleNotFoundError:
        print("⚠️ onnx package not installed, skipping ONNX export. Run `pip install onnx` and re-run export_fusion_for_matlab.py later.")

    # 4. Temperature scaling, GNN, dashboard (same behavior as before)
    snr_val = payload["snr"][payload["val_idx"]]
    sigmoid_cal = calibrate_temperature_per_bin(model, val_loader, snr_val)

    if RUN_GNN:
        run_gnn_fast(model, payload)

    realtime_dashboard(model, payload, sigmoid_cal)
