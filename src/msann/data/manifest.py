import re
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from msann.data.preprocessing import load_volume
from msann.config import params


def _patient_num(path):
    """Return patient number as int using regex. Files are all formated the similarly"""
    return int(re.match(r"P(\d+)", path.name).group(1))


def build_manifest(data_root, modalities = params["manifest"]["modalities"], excluded_patients=params["exclusions"]["excluded_patients"]):
    """
    Build df to track scans. One row per scan. Paths are relative to your machine's data root

    1. Read the files. Different structures based on the dataset's pre-determined train/test split
    2. Create manifest based on this data. This has info on the scans as well as its file path for later.
    3. Create our splits: pre-training (1 timepoint) versus experimental (>1 timepoint)
    """
    data_root = Path(data_root)
    rows = []

    for orig_split in ("train", "test"):
        for pdir in sorted((data_root / orig_split).iterdir(), key=_patient_num):
            pid = pdir.name
            tp_dirs = sorted(
                (d for d in pdir.iterdir() if d.is_dir() and re.fullmatch(r"T\d+", d.name)), key=lambda d:int(d.name[1: ]),
            )

            # Some have multiple timepoints (folders w timeperiods) while others will just have one (single scan)
            scans = [(d.name, d) for d in tp_dirs] if tp_dirs else [(None, pdir)]
            for tp, base in scans:
                stem = f"{pid}_{tp}" if tp else pid
                row = {"patient_id": pid, "orig_split": orig_split, "timepoint": tp}
                for mod in modalities:
                    f = base / f"{stem}_{mod.upper()}.nii.gz"
                    # Concerning if file doesn't exist for a modality (since they should). Double check if this comes up
                    if not f.exists():
                        raise ValueError(f"File for '{stem}' is not found. Please double check the files.")
                    # Store path relative to root (can work on whatever machine)
                    # Easy way to store for preprocessing and data loading
                    row[f"{mod}_path"] = f.relative_to(data_root).as_posix()
                rows.append(row)


    manifest = pd.DataFrame(rows)

    # how many time points per patient
    n_tp = manifest[manifest["orig_split"] == "train"].groupby("patient_id")["timepoint"].nunique()
    manifest["n_timepoints"] = manifest["patient_id"].map(n_tp).fillna(1).astype(int)

    # experiment or pretrain
    manifest["role"] = np.where(
        manifest["n_timepoints"] >= 2,
        "experiment",
        "pretrain"
    )

    # drop any excluded patients (likely voxel issue)
    if len(excluded_patients) != 0:

        if set(excluded_patients) - set(manifest["patient_id"]):
            raise ValueError("Please ensure that your excluded patient IDs are correct")
        
        included = ~manifest["patient_id"].isin(excluded_patients)
        return manifest[included].reset_index(drop=True)

    return manifest


def add_lesion_voxels(manifest, data_root):
    """Add col that has lesion voxel count"""

    manifest = manifest.copy()

    manifest["lesion_voxels"] = [int((load_volume(Path(data_root) / p) > 0).sum()) for p in manifest["mask_path"]]

    return manifest


def assign_folds(manifest, seed, val_ratio=params["data_prep"]["val_fraction"]):
    """Stratify by lesion sizes. Cut into blocks and pick one from each for validation"""

    manifest = manifest.copy()
    pretrain_pool = manifest[manifest["role"]=="pretrain"]

    rng = np.random.default_rng(seed)
    n_val = round(len(pretrain_pool)*val_ratio)
    order = pretrain_pool.sort_values("lesion_voxels").index.to_numpy()
    fold = pd.Series("train", index=pretrain_pool.index)

    for block in np.array_split(order, n_val):
        fold[rng.choice(block)] = "val"

    manifest["fold"] = fold

    return manifest