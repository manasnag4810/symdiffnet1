#!/usr/bin/env python3
"""
data.py - Dataset preparation utilities for SymDiffNet (anonymous release)

This script:
1) Optionally downloads CQ500 via Kaggle API (requires kaggle.json).
2) Builds a manifest CSV for training/eval.
3) Does NOT create any dummy labels.
4) Keeps datasets consistent with the paper: CQ500 + RSNA-ICH external subset.

Expected folder structure after you prepare data:
data/
  cq500/
    images/            # NIfTI volumes (.nii or .nii.gz) OR DICOM folders (optional)
    labels/            # CSV or JSON with MLS mm values (from reports) and optional risk labels
  rsna_ich_external/
    images/            # NIfTI volumes (.nii or .nii.gz) for external test subset
    labels/            # CSV with MLS mm values (from neuroradiologist review) and optional risk labels

Outputs:
data/manifests/
  cq500_manifest.csv
  rsna_manifest.csv
"""

import os
import csv
import argparse
from pathlib import Path
from typing import Optional, Dict, List

# -------------------------
# Paths
# -------------------------
ROOT = Path("data")
CQ500_DIR = ROOT / "cq500"
RSNA_DIR = ROOT / "rsna_ich_external"
MANIFEST_DIR = ROOT / "manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Kaggle download (CQ500)
# -------------------------
def download_cq500_kaggle(kaggle_dataset: str, out_dir: Path) -> None:
    """
    Download CQ500 from Kaggle using kaggle CLI.
    You must have kaggle.json configured in ~/.kaggle/ or set KAGGLE_CONFIG_DIR.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading Kaggle dataset: {kaggle_dataset}")
    os.system("pip -q install kaggle")
    os.system(f"kaggle datasets download -d {kaggle_dataset} -p {out_dir} --unzip")
    print(f"[INFO] Download complete: {out_dir}")


# -------------------------
# Label loading
# -------------------------
def load_labels_csv(labels_csv: Path) -> Dict[str, Dict[str, float]]:
    """
    Reads labels CSV with columns:
      id, mls_mm, (optional) risk
    Returns dict: id -> {"mls_mm": float, "risk": float|None}
    """
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

    labels: Dict[str, Dict[str, float]] = {}
    with labels_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "mls_mm"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"labels CSV must contain columns: {sorted(required)}")

        for row in reader:
            sid = row["id"].strip()
            mls_mm = float(row["mls_mm"])
            entry = {"mls_mm": mls_mm}
            if "risk" in row and row["risk"] not in (None, "", "NA", "NaN"):
                entry["risk"] = float(row["risk"])
            labels[sid] = entry
    return labels


# -------------------------
# Manifest building
# -------------------------
def find_nii_files(images_dir: Path) -> Dict[str, Path]:
    """
    Finds .nii/.nii.gz volumes.
    Returns mapping: stem_id -> path
    Example: images/CT_0001.nii.gz -> id "CT_0001"
    """
    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    files = list(images_dir.glob("*.nii")) + list(images_dir.glob("*.nii.gz"))
    if len(files) == 0:
        raise RuntimeError(f"No NIfTI files found in: {images_dir}")

    mapping: Dict[str, Path] = {}
    for p in files:
        # handle .nii.gz
        name = p.name
        if name.endswith(".nii.gz"):
            sid = name[:-7]
        elif name.endswith(".nii"):
            sid = name[:-4]
        else:
            continue
        mapping[sid] = p
    return mapping


def write_manifest_csv(
    out_csv: Path,
    image_map: Dict[str, Path],
    labels: Optional[Dict[str, Dict[str, float]]] = None,
) -> None:
    """
    Writes a manifest CSV with columns:
      id,image_path,mls_mm,(optional)risk
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    has_labels = labels is not None

    # keep only entries present in image_map
    ids = sorted(image_map.keys())

    fieldnames = ["id", "image_path"]
    if has_labels:
        fieldnames.append("mls_mm")
        # risk optional, include if any label has it
        include_risk = any("risk" in v for v in labels.values()) if labels else False
        if include_risk:
            fieldnames.append("risk")
    else:
        include_risk = False

    n_written = 0
    n_missing_labels = 0

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for sid in ids:
            row = {"id": sid, "image_path": str(image_map[sid])}
            if has_labels:
                if sid not in labels:
                    n_missing_labels += 1
                    continue
                row["mls_mm"] = float(labels[sid]["mls_mm"])
                if include_risk and "risk" in labels[sid]:
                    row["risk"] = float(labels[sid]["risk"])
            writer.writerow(row)
            n_written += 1

    print(f"[INFO] Manifest written: {out_csv} (rows={n_written})")
    if has_labels and n_missing_labels > 0:
        print(f"[WARN] Skipped {n_missing_labels} scans with missing labels (id mismatch).")


def build_cq500_manifest(cq500_root: Path) -> Path:
    images_dir = cq500_root / "images"
    labels_csv = cq500_root / "labels" / "labels.csv"  # you provide this
    image_map = find_nii_files(images_dir)
    labels = load_labels_csv(labels_csv)
    out_csv = MANIFEST_DIR / "cq500_manifest.csv"
    write_manifest_csv(out_csv, image_map, labels)
    return out_csv


def build_rsna_manifest(rsna_root: Path) -> Path:
    images_dir = rsna_root / "images"
    labels_csv = rsna_root / "labels" / "labels.csv"  # neuroradiologist-reviewed subset
    image_map = find_nii_files(images_dir)
    labels = load_labels_csv(labels_csv)
    out_csv = MANIFEST_DIR / "rsna_manifest.csv"
    write_manifest_csv(out_csv, image_map, labels)
    return out_csv


# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download_cq500", action="store_true",
                        help="Download CQ500 from Kaggle (requires kaggle.json).")
    parser.add_argument("--kaggle_dataset", type=str, default="masoudnickparvar/cq500",
                        help="Kaggle dataset slug for CQ500.")
    parser.add_argument("--build_manifests", action="store_true",
                        help="Build CQ500 and RSNA manifest CSVs.")
    args = parser.parse_args()

    if args.download_cq500:
        # This downloads into data/cq500/ (you may need to move/rename folders into cq500/images)
        download_cq500_kaggle(args.kaggle_dataset, CQ500_DIR)

        print("\n[NOTE] After download, ensure NIfTI files are placed in:")
        print("  data/cq500/images/")
        print("and labels CSV is placed in:")
        print("  data/cq500/labels/labels.csv")
        print("with columns: id, mls_mm, (optional) risk\n")

    if args.build_manifests:
        print("[INFO] Building CQ500 manifest...")
        cq500_csv = build_cq500_manifest(CQ500_DIR)
        print(f"[OK] CQ500 manifest: {cq500_csv}")

        # RSNA subset is optional; build only if folder exists
        if (RSNA_DIR / "images").exists() and (RSNA_DIR / "labels" / "labels.csv").exists():
            print("[INFO] Building RSNA-ICH external subset manifest...")
            rsna_csv = build_rsna_manifest(RSNA_DIR)
            print(f"[OK] RSNA manifest: {rsna_csv}")
        else:
            print("[WARN] RSNA external subset not found. Skipping.")
            print("Place RSNA subset NIfTI files in: data/rsna_ich_external/images/")
            print("Place labels CSV in: data/rsna_ich_external/labels/labels.csv")

    if not args.download_cq500 and not args.build_manifests:
        parser.print_help()


if __name__ == "__main__":
    main()