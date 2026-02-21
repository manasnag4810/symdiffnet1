#!/usr/bin/env python3
"""
eval_symdiffnet.py - Evaluation script for SymDiffNet (no GCS)

Inputs:
- manifest CSV: id,image_path,mls_mm,(optional)risk
- checkpoint: torch .pt containing model state_dict

Outputs:
- MLS MAE (mm)
- Pearson correlation (MLS)
- AUC for MLS detection (>5 mm)
- Optional: Risk AUC if risk labels exist
- Writes predictions CSV

Usage:
python eval_symdiffnet.py \
  --manifest data/manifests/cq500_manifest.csv \
  --ckpt runs/symdiffnet_train/best.pt \
  --out_csv runs/preds_cq500.csv
"""

from __future__ import annotations

import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import nibabel as nib

from symdiffnet import SymDiffNet, DiffusionSchedule, DiffusionConfig, flow_nll, edl_loss  # model-only file


# -----------------------------
# Preprocess (must match training)
# -----------------------------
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


# -----------------------------
# Dataset
# -----------------------------
class ManifestDataset(Dataset):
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

    def __getitem__(self, i: int) -> Dict[str, object]:
        r = self.items[i]
        x = load_nifti(r["image_path"])
        x = center_crop_or_pad(x, self.spatial_size)
        x = normalize_ct(x)
        x = torch.from_numpy(x)[None, ...]  # (1,H,W,D)

        out: Dict[str, object] = {
            "id": r["id"],
            "image": x,
            "mls_mm": float(r["mls_mm"]) if r.get("mls_mm", "") not in ("", "NA", "NaN") else None,
            "risk": float(r["risk"]) if r.get("risk", "") not in ("", "NA", "NaN") else None,
        }
        return out


# -----------------------------
# Metrics
# -----------------------------
def pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    AUC without sklearn (rank-based).
    y_true in {0,1}.
    """
    y_true = y_true.astype(np.int64)
    y_score = y_score.astype(np.float64)

    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)

    # average ranks for ties
    # (simple tie handling)
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = ranks[order[i:j + 1]].mean()
            ranks[order[i:j + 1]] = avg
        i = j + 1

    sum_ranks_pos = ranks[pos].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


# -----------------------------
# Eval
# -----------------------------
@torch.no_grad()
def evaluate(
    manifest: str,
    ckpt_path: str,
    out_csv: str,
    spatial_size: Tuple[int, int, int],
    batch_size: int = 1,
    num_workers: int = 2,
    device_str: Optional[str] = None,
    mls_threshold_mm: float = 5.0,
) -> None:
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    ds = ManifestDataset(manifest, spatial_size)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = SymDiffNet().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)

    # Accept both {"model": state_dict} and pure state_dict
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()

    ids: List[str] = []
    gt_m: List[float] = []
    pred_m: List[float] = []
    gt_risk: List[Optional[float]] = []
    pred_risk: List[float] = []
    pred_unc: List[float] = []

    for batch in ld:
        x = batch["image"].to(device)  # (B,1,H,W,D)
        out = model(x)

        m_hat = out["m_hat"].detach().cpu().numpy()
        r_hat = out["risk"].detach().cpu().numpy()
        u_hat = out["uncertainty"].detach().cpu().numpy()

        bsz = x.size(0)
        for i in range(bsz):
            ids.append(str(batch["id"][i]))
            gt_m.append(float(batch["mls_mm"][i]) if batch["mls_mm"][i] is not None else float("nan"))
            pred_m.append(float(m_hat[i]))
            gt_risk.append(float(batch["risk"][i]) if batch["risk"][i] is not None else None)
            pred_risk.append(float(r_hat[i]))
            pred_unc.append(float(u_hat[i]))

    gt_m_np = np.array(gt_m, dtype=np.float32)
    pred_m_np = np.array(pred_m, dtype=np.float32)

    mae = float(np.nanmean(np.abs(pred_m_np - gt_m_np)))
    corr = pearsonr(pred_m_np[~np.isnan(gt_m_np)], gt_m_np[~np.isnan(gt_m_np)])

    # AUC for MLS detection (> threshold)
    y_true = (gt_m_np > mls_threshold_mm).astype(np.int64)
    y_score = pred_m_np  # using predicted MLS as detection score
    auc_mls = auc_binary(y_true, y_score)

    # Risk AUC if labels exist
    has_risk = any(v is not None for v in gt_risk)
    auc_risk = float("nan")
    if has_risk:
        y_r = np.array([1 if (v is not None and v > 0.5) else 0 for v in gt_risk], dtype=np.int64)
        s_r = np.array(pred_risk, dtype=np.float64)
        # only keep rows that have label
        keep = np.array([v is not None for v in gt_risk], dtype=bool)
        auc_risk = auc_binary(y_r[keep], s_r[keep])

    # Write predictions
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gt_mls_mm", "pred_mls_mm", "gt_risk", "pred_risk", "pred_uncertainty"])
        for i in range(len(ids)):
            w.writerow([ids[i], gt_m[i], pred_m[i], gt_risk[i], pred_risk[i], pred_unc[i]])

    print(f"[EVAL] Manifest: {manifest}")
    print(f"  MLS MAE (mm): {mae:.4f}")
    print(f"  Pearson Corr: {corr:.4f}")
    print(f"  AUC (MLS > {mls_threshold_mm:.1f} mm): {auc_mls:.4f}")
    if has_risk:
        print(f"  Risk AUC: {auc_risk:.4f}")
    print(f"  Saved predictions: {out_csv}")


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out_csv", type=str, default="runs/preds.csv")
    p.add_argument("--H", type=int, default=128)
    p.add_argument("--W", type=int, default=128)
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--mls_thr", type=float, default=5.0)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    evaluate(
        manifest=a.manifest,
        ckpt_path=a.ckpt,
        out_csv=a.out_csv,
        spatial_size=(a.H, a.W, a.D),
        batch_size=a.batch,
        num_workers=a.workers,
        device_str=a.device,
        mls_threshold_mm=a.mls_thr,
    )