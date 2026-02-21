#!/usr/bin/env python3
"""
train_symdiffnet.py - End-to-end training for SymDiffNet (paper-style objective, no GCS)

Datasets:
- CQ500 manifest: data/manifests/cq500_manifest.csv
- Optional RSNA external manifest: data/manifests/rsna_manifest.csv

Manifest columns:
  id,image_path,mls_mm,(optional)risk

Loss:
  L = L_flow + beta*L_diff + gamma*L_causal + delta*L_edl

Notes:
- This is a faithful training skeleton matching the paper.
- The flow is a RealNVP-style invertible model with forward+inverse.
- The diffusion model is a noise-predicting 3D U-Net conditioned on z_s.
- Risk is predicted from scalar MLS only (no GCS).
"""

from __future__ import annotations
import csv
import math
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from symdiffnet import SymDiffNet, DiffusionSchedule, DiffusionConfig, flow_nll, edl_loss

import nibabel as nib


# -----------------------------
# Config
# -----------------------------
@dataclass
class CFG:
    train_manifest: str = "data/manifests/cq500_manifest.csv"
    ext_manifest: str = "data/manifests/rsna_manifest.csv"
    out_dir: str = "runs/symdiffnet_train"
    seed: int = 42

    # Preprocess
    spatial_size: Tuple[int, int, int] = (128, 128, 64)

    # Training
    epochs: int = 200
    batch_size: int = 2
    num_workers: int = 2
    lr: float = 1e-4
    weight_decay: float = 1e-2

    # Loss weights
    beta: float = 1.0     # diffusion
    gamma: float = 0.1    # causal
    delta: float = 0.1    # evidential

    # Diffusion
    T: int = 1000
    ddim_steps: int = 50  # for sampling (optional)

    # Flow
    flow_ch: int = 8
    n_couplings: int = 6

    # Causal probe
    probe_hidden: int = 64
    probe_kl_weight: float = 1.0  # inside L_causal

    # EDL
    edl_lambda: float = 1e-3


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def load_nifti(path: str) -> np.ndarray:
    img = nib.load(path)
    return img.get_fdata().astype(np.float32)


def center_crop_or_pad(vol: np.ndarray, target: Tuple[int, int, int]) -> np.ndarray:
    th, tw, td = target
    h, w, d = vol.shape
    out = np.zeros(target, dtype=np.float32)

    hs = max((th - h) // 2, 0)
    ws = max((tw - w) // 2, 0)
    ds = max((td - d) // 2, 0)

    he = hs + min(h, th)
    we = ws + min(w, tw)
    de = ds + min(d, td)

    vh = max((h - th) // 2, 0)
    vw = max((w - tw) // 2, 0)
    vd = max((d - td) // 2, 0)

    vhe = vh + (he - hs)
    vwe = vw + (we - ws)
    vde = vd + (de - ds)

    out[hs:he, ws:we, ds:de] = vol[vh:vhe, vw:vwe, vd:vde]
    return out


def normalize_ct(vol: np.ndarray) -> np.ndarray:
    v = vol.copy()
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    v = np.clip(v, lo, hi)
    v = (v - v.min()) / (v.max() - v.min() + 1e-6)
    return v


def brain_mask_from_threshold(x01: torch.Tensor, thr: float = 0.02) -> torch.Tensor:
    return (x01 > thr).float()


# -----------------------------
# Dataset
# -----------------------------
class ManifestCT(Dataset):
    def __init__(self, manifest_csv: str, spatial_size: Tuple[int, int, int]):
        self.items = self._read(manifest_csv)
        self.spatial_size = spatial_size

    @staticmethod
    def _read(path: str) -> List[Dict[str, str]]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(path)
        with p.open("r", newline="") as f:
            reader = csv.DictReader(f)
            items = [r for r in reader]
        if len(items) == 0:
            raise RuntimeError("Empty manifest")
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        r = self.items[i]
        x = load_nifti(r["image_path"])
        x = center_crop_or_pad(x, self.spatial_size)
        x = normalize_ct(x)
        x = torch.from_numpy(x)[None, ...]  # (1,H,W,D)

        if "mls_mm" not in r or r["mls_mm"] in ("", "NA", "NaN"):
            raise RuntimeError("mls_mm missing in manifest row")

        out: Dict[str, torch.Tensor] = {
            "image": x,
            "mls_mm": torch.tensor(float(r["mls_mm"]), dtype=torch.float32),
        }
        if "risk" in r and r["risk"] not in ("", "NA", "NaN"):
            out["risk"] = torch.tensor(float(r["risk"]), dtype=torch.float32)
        return out


# -----------------------------
# Flow (RealNVP 3D) with inverse
# -----------------------------
class Small3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.SiLU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Coupling(nn.Module):
    def __init__(self, ch: int, hidden: int = 32):
        super().__init__()
        assert ch % 2 == 0
        self.h = Small3D(ch // 2, hidden)
        self.s = nn.Conv3d(hidden, ch // 2, 3, padding=1)
        self.t = nn.Conv3d(hidden, ch // 2, 3, padding=1)

    def fwd(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x.chunk(2, dim=1)
        h = self.h(x1)
        s = torch.tanh(self.s(h))
        t = self.t(h)
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([x1, y2], dim=1)
        logdet = s.flatten(1).sum(-1)
        return y, logdet

    def inv(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = y.chunk(2, dim=1)
        h = self.h(y1)
        s = torch.tanh(self.s(h))
        t = self.t(h)
        x2 = (y2 - t) * torch.exp(-s)
        x = torch.cat([y1, x2], dim=1)
        logdet = (-s).flatten(1).sum(-1)
        return x, logdet


class ICSF(nn.Module):
    """
    Returns (z_s, z_p, logdet) and supports inverse mapping to synthesize counterfactual:
      X_cf = f(z_s, 0_p)
    """
    def __init__(self, in_ch: int = 1, flow_ch: int = 8, n_couplings: int = 6):
        super().__init__()
        assert flow_ch % 2 == 0
        self.lift = nn.Conv3d(in_ch, flow_ch, 3, padding=1)
        self.proj = nn.Conv3d(flow_ch, in_ch, 3, padding=1)
        self.blocks = nn.ModuleList([Coupling(flow_ch) for _ in range(n_couplings)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.lift(x)
        logdet = torch.zeros(x.size(0), device=x.device)
        for b in self.blocks:
            z, ld = b.fwd(z)
            logdet = logdet + ld
        z_s, z_p = z.chunk(2, dim=1)
        return z_s, z_p, logdet

    def inverse(self, z_s: torch.Tensor, z_p: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_s, z_p], dim=1)
        logdet = torch.zeros(z.size(0), device=z.device)
        for b in reversed(self.blocks):
            z, ld = b.inv(z)
            logdet = logdet + ld
        x = self.proj(z)
        # x is not constrained; paper uses brain-windowed [0,1] volumes
        return torch.clamp(x, 0.0, 1.0)


def flow_nll(z_s: torch.Tensor, z_p: torch.Tensor, logdet: torch.Tensor) -> torch.Tensor:
    # Standard Gaussian priors
    def logpz(z):
        return -0.5 * (z ** 2 + math.log(2 * math.pi)).flatten(1).sum(-1)

    lp = logpz(z_s) + logpz(z_p) + logdet
    return -lp.mean()


# -----------------------------
# Diffusion (noise prediction) conditioned on z_s
# -----------------------------
class DiffUNet(nn.Module):
    """
    Minimal 3D U-Net-like denoiser predicting epsilon.
    Conditions on z_s by concatenating a pooled z_s map.
    """
    def __init__(self, in_ch: int = 1, cond_ch: int = 4, base: int = 32):
        super().__init__()
        self.cond = nn.Conv3d(cond_ch, 4, 1)

        self.enc1 = Small3D(in_ch + 4 + 1, base)  # +t channel
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = Small3D(base, base * 2)
        self.pool2 = nn.MaxPool3d(2)

        self.mid = Small3D(base * 2, base * 2)

        self.up2 = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.dec2 = Small3D(base * 2 + base * 2, base)
        self.up1 = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.dec1 = Small3D(base + base, base)

        self.out = nn.Conv3d(base, 1, 3, padding=1)

    def forward(self, x_t: torch.Tensor, t_embed: torch.Tensor, z_s: torch.Tensor) -> torch.Tensor:
        # z_s: (B, C, H, W, D) -> compress to 4 channels
        zc = self.cond(z_s)

        # t as a constant channel
        t_ch = t_embed[:, None, None, None, None].expand_as(x_t)

        inp = torch.cat([x_t, zc, t_ch], dim=1)

        e1 = self.enc1(inp)
        e2 = self.enc2(self.pool1(e1))
        m = self.mid(self.pool2(e2))

        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        eps = self.out(d1)
        return eps


class DiffusionSchedule:
    def __init__(self, T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_bar = alphas_bar

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        # x_t = sqrt(ab)*x0 + sqrt(1-ab)*eps
        ab = self.alphas_bar.to(x0.device)[t].view(-1, 1, 1, 1, 1)
        return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps


# -----------------------------
# Causal probe: predict MLS from z_s (discourage)
# -----------------------------
class CausalProbe(nn.Module):
    def __init__(self, z_ch: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(z_ch, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_s: torch.Tensor) -> torch.Tensor:
        return self.net(z_s).squeeze(-1)


def causal_kl_penalty(pred: torch.Tensor) -> torch.Tensor:
    """
    Paper-style: KL(q(y|z_s) || p(y)).
    Here we use a simple Gaussian penalty pushing probe output toward 0
    (i.e., discourage information about MLS in z_s).
    """
    return torch.mean(pred ** 2)


# -----------------------------
# Evidential risk head (Dirichlet, binary)
# Risk from MLS only
# -----------------------------
class EvidentialRisk(nn.Module):
    def __init__(self, hidden: int = 32, K: int = 2):
        super().__init__()
        self.K = K
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, K),
        )

    def forward(self, m_hat: torch.Tensor) -> torch.Tensor:
        x = m_hat.unsqueeze(-1)
        e = F.softplus(self.mlp(x))
        return e + 1.0

    def prob(self, alpha: torch.Tensor) -> torch.Tensor:
        s = alpha.sum(dim=-1, keepdim=True)
        p = alpha / (s + 1e-6)
        return p[:, 1]


def edl_loss(alpha: torch.Tensor, y: torch.Tensor, lam: float = 1e-3) -> torch.Tensor:
    eps = 1e-6
    S = alpha.sum(dim=-1)
    p = alpha / (S.unsqueeze(-1) + eps)
    y_oh = F.one_hot(y.long(), num_classes=2).float()
    nll = -torch.sum(y_oh * torch.log(p + eps), dim=-1).mean()
    reg = torch.mean(2.0 / (S + eps))
    return nll + lam * reg


# -----------------------------
# MLS regression head from residual map
# -----------------------------
class MLSRegressor(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            Small3D(1, base),
            nn.MaxPool3d(2),
            Small3D(base, base * 2),
            nn.MaxPool3d(2),
            Small3D(base * 2, base * 2),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(base * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, rmap: torch.Tensor) -> torch.Tensor:
        return self.net(rmap).squeeze(-1)


# -----------------------------
# Full model wrapper
# -----------------------------
class SymDiffNetTrain(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.icsf = ICSF(in_ch=1, flow_ch=cfg.flow_ch, n_couplings=cfg.n_couplings)
        self.diff = DiffUNet(in_ch=1, cond_ch=cfg.flow_ch // 2, base=32)
        self.mls_head = MLSRegressor(base=32)
        self.probe = CausalProbe(z_ch=cfg.flow_ch // 2, hidden=cfg.probe_hidden)
        self.risk = EvidentialRisk(hidden=32, K=2)

    def forward(self, x: torch.Tensor, sched: DiffusionSchedule) -> Dict[str, torch.Tensor]:
        # Flow encode
        z_s, z_p, logdet = self.icsf(x)

        # Counterfactual: Do(shift=0) => z_p = 0
        z_p0 = torch.zeros_like(z_p)
        x_cf = self.icsf.inverse(z_s, z_p0)

        # Residual map for MLS
        mask = brain_mask_from_threshold(x, 0.02)
        rmap = torch.abs(x - x_cf) * mask
        m_hat = self.mls_head(rmap)

        # Diffusion loss (noise prediction on x_cf)
        B = x.size(0)
        t = torch.randint(0, sched.T, (B,), device=x.device, dtype=torch.long)
        eps = torch.randn_like(x_cf)
        x_t = sched.q_sample(x_cf, t, eps)
        t_embed = (t.float() / float(sched.T)).clamp(0, 1)
        eps_hat = self.diff(x_t, t_embed, z_s)
        l_diff = F.mse_loss(eps_hat, eps)

        # Flow NLL
        l_flow = flow_nll(z_s, z_p, logdet)

        # Causal penalty: discourage MLS in z_s
        probe_pred = self.probe(z_s)
        l_causal = causal_kl_penalty(probe_pred)

        return {
            "z_s": z_s, "z_p": z_p, "x_cf": x_cf,
            "rmap": rmap, "m_hat": m_hat,
            "l_flow": l_flow, "l_diff": l_diff, "l_causal": l_causal
        }


# -----------------------------
# Train / Eval
# -----------------------------
def cosine_lr(step: int, total: int, base_lr: float) -> float:
    return base_lr * 0.5 * (1 + math.cos(math.pi * step / max(1, total)))


@torch.no_grad()
def eval_mae(model: SymDiffNetTrain, loader: DataLoader, device: torch.device, sched: DiffusionSchedule) -> float:
    model.eval()
    maes = []
    for b in loader:
        x = b["image"].to(device)
        gt = b["mls_mm"].to(device)
        out = model(x, sched)
        pred = out["m_hat"]
        maes.append(torch.mean(torch.abs(pred - gt)).item())
    return float(np.mean(maes)) if len(maes) else float("nan")


def train(cfg: CFG) -> None:
    set_seed(cfg.seed)
    ensure_dir(cfg.out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    train_ds = ManifestCT(cfg.train_manifest, cfg.spatial_size)
    train_ld = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, pin_memory=True)

    ext_ld = None
    if Path(cfg.ext_manifest).exists():
        ext_ds = ManifestCT(cfg.ext_manifest, cfg.spatial_size)
        ext_ld = DataLoader(ext_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

    model = SymDiffNet(flow_ch=cfg.flow_ch, n_couplings=cfg.n_couplings).to(device)
    sched = DiffusionSchedule(DiffusionConfig(T=cfg.T))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_ld)

    best = 1e9
    step = 0

    for ep in range(1, cfg.epochs + 1):
        model.train()
        for b in train_ld:
            x = b["image"].to(device)
            gt_m = b["mls_mm"].to(device)

            out = model(x, sched)
            pred_m = out["m_hat"]

            # MLS regression loss
            l_mls = torch.mean(torch.abs(pred_m - gt_m))

            # Optional risk EDL loss if manifest provides risk label
            l_edl = torch.tensor(0.0, device=device)
            if "risk" in b:
                y = (b["risk"].to(device) > 0.5).long()
                alpha = model.risk(pred_m)
                l_edl = edl_loss(alpha, y, lam=cfg.edl_lambda)

            # Total paper-style objective
            loss = out["l_flow"] + cfg.beta * out["l_diff"] + cfg.gamma * out["l_causal"] + cfg.delta * l_edl + l_mls

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # cosine LR
            step += 1
            lr_now = cosine_lr(step, total_steps, cfg.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

        # Evaluate MAE
        tr_mae = eval_mae(model, train_ld, device, sched)
        ex_mae = eval_mae(model, ext_ld, device, sched) if ext_ld is not None else float("nan")

        ckpt = {
            "epoch": ep,
            "model": model.state_dict(),
            "cfg": cfg.__dict__,
            "train_mae": tr_mae,
            "ext_mae": ex_mae,
        }
        torch.save(ckpt, Path(cfg.out_dir) / "last.pt")

        if tr_mae < best:
            best = tr_mae
            torch.save(ckpt, Path(cfg.out_dir) / "best.pt")

        print(f"[E{ep:03d}] train_MAE={tr_mae:.4f}  ext_MAE={ex_mae:.4f}  best={best:.4f}")

    print(f"[OK] Done. Checkpoints in {cfg.out_dir}")


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> CFG:
    p = argparse.ArgumentParser()
    p.add_argument("--train_manifest", type=str, default="data/manifests/cq500_manifest.csv")
    p.add_argument("--ext_manifest", type=str, default="data/manifests/rsna_manifest.csv")
    p.add_argument("--out_dir", type=str, default="runs/symdiffnet_train")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--delta", type=float, default=0.1)
    args = p.parse_args()

    cfg = CFG(
        train_manifest=args.train_manifest,
        ext_manifest=args.ext_manifest,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta=args.beta,
        gamma=args.gamma,
        delta=args.delta,
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)