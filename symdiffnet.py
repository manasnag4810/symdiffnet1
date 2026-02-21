#!/usr/bin/env python3
"""
symdiffnet.py - Model definitions for SymDiffNet (anonymous, model-only, no GCS)

Components:
- ICSF: invertible flow producing z_s (symmetry/anatomy) and z_p (pathology/shift)
- Counterfactual: Do(shift=0) via inverse flow with z_p = 0
- Residual map: R = |X - X_cf| * 1_brain
- MLS head: scalar MLS (mm) regressed from residual map
- Risk head: evidential Dirichlet risk from MLS only (no GCS)
- DiffUNet + DiffusionSchedule: for training diffusion loss on X_cf (used by training script)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utilities
# -----------------------------
def brain_mask_from_threshold(x01: torch.Tensor, thr: float = 0.02) -> torch.Tensor:
    """Cheap brain-ish mask in [0,1] volume. Replace with a real brain mask if available."""
    return (x01 > thr).float()


# -----------------------------
# Basic blocks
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


# -----------------------------
# ICSF: RealNVP-style invertible flow (3D)
# -----------------------------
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
    Invertible flow:
      z = g(x), x = g^{-1}(z)
    Split z into (z_s, z_p).
    """
    def __init__(self, in_ch: int = 1, flow_ch: int = 8, n_couplings: int = 6):
        super().__init__()
        assert flow_ch % 2 == 0
        self.flow_ch = flow_ch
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
        for b in reversed(self.blocks):
            z, _ = b.inv(z)
        x = self.proj(z)
        return torch.clamp(x, 0.0, 1.0)


def flow_nll(z_s: torch.Tensor, z_p: torch.Tensor, logdet: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood under standard normal priors + change-of-variables."""
    def logpz(z: torch.Tensor) -> torch.Tensor:
        return -0.5 * (z**2 + math.log(2 * math.pi)).flatten(1).sum(-1)
    lp = logpz(z_s) + logpz(z_p) + logdet
    return -lp.mean()


# -----------------------------
# Diffusion (noise prediction) conditioned on z_s
# -----------------------------
@dataclass
class DiffusionConfig:
    T: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02


class DiffusionSchedule:
    def __init__(self, cfg: DiffusionConfig):
        self.T = cfg.T
        betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.T)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_bar = alphas_bar

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        ab = self.alphas_bar.to(x0.device)[t].view(-1, 1, 1, 1, 1)
        return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps


class DiffUNet(nn.Module):
    """
    Minimal 3D denoiser predicting epsilon.
    Conditions on z_s by compressing it to 4 channels and concatenating.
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
        zc = self.cond(z_s)
        t_ch = t_embed[:, None, None, None, None].expand_as(x_t)
        inp = torch.cat([x_t, zc, t_ch], dim=1)

        e1 = self.enc1(inp)
        e2 = self.enc2(self.pool1(e1))
        m = self.mid(self.pool2(e2))

        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out(d1)


# -----------------------------
# Heads
# -----------------------------
class MLSRegressor(nn.Module):
    """Regress scalar MLS (mm) from residual asymmetry map."""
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


class EvidentialRisk(nn.Module):
    """Binary risk via Dirichlet evidence over K=2 classes. Input: MLS only."""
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
        return e + 1.0  # alpha

    def prob(self, alpha: torch.Tensor) -> torch.Tensor:
        s = alpha.sum(dim=-1, keepdim=True)
        p = alpha / (s + 1e-6)
        return p[:, 1]

    def uncertainty(self, alpha: torch.Tensor) -> torch.Tensor:
        s = alpha.sum(dim=-1)
        u = float(self.K) / (s + 1e-6)
        return torch.clamp(u, 0.0, 1.0)


def edl_loss(alpha: torch.Tensor, y: torch.Tensor, lam: float = 1e-3) -> torch.Tensor:
    eps = 1e-6
    S = alpha.sum(dim=-1)
    p = alpha / (S.unsqueeze(-1) + eps)
    y_oh = F.one_hot(y.long(), num_classes=2).float()
    nll = -torch.sum(y_oh * torch.log(p + eps), dim=-1).mean()
    reg = torch.mean(2.0 / (S + eps))
    return nll + lam * reg


# -----------------------------
# SymDiffNet model (forward produces counterfactual + residual + MLS + risk)
# -----------------------------
class SymDiffNet(nn.Module):
    def __init__(self, flow_ch: int = 8, n_couplings: int = 6):
        super().__init__()
        self.icsf = ICSF(in_ch=1, flow_ch=flow_ch, n_couplings=n_couplings)
        self.mls_head = MLSRegressor(base=32)
        self.risk_head = EvidentialRisk(hidden=32, K=2)

        # diffusion denoiser used by training script
        self.diff_denoiser = DiffUNet(in_ch=1, cond_ch=flow_ch // 2, base=32)

    def counterfactual(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute z_s, z_p and counterfactual X_cf = f(z_s, 0)."""
        z_s, z_p, logdet = self.icsf(x)
        z_p0 = torch.zeros_like(z_p)
        x_cf = self.icsf.inverse(z_s, z_p0)
        return {"z_s": z_s, "z_p": z_p, "logdet": logdet, "x_cf": x_cf}

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x: (B,1,H,W,D) in [0,1]
        Returns:
          x_cf, rmap, m_hat, risk_prob, uncertainty
        """
        pack = self.counterfactual(x)
        x_cf = pack["x_cf"]

        mask = brain_mask_from_threshold(x, 0.02)
        rmap = torch.abs(x - x_cf) * mask

        m_hat = self.mls_head(rmap)
        alpha = self.risk_head(m_hat)
        risk = self.risk_head.prob(alpha)
        uncertainty = self.risk_head.uncertainty(alpha)

        return {
            **pack,
            "rmap": rmap,
            "m_hat": m_hat,
            "alpha": alpha,
            "risk": risk,
            "uncertainty": uncertainty,
        }