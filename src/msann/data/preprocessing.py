import nibabel as nib
import numpy as np
from pathlib import Path
import yaml

from msann.config import params

def load_volume(path):
    """Load brain volume as np array"""
    return np.asarray(nib.load(path).dataobj, dtype=np.float32)

def check_brain_voxels(
        vol,
        label,
        min_voxels=params["preprocessing"]["min_voxels"],
        max_voxels=params["preprocessing"]["max_voxels"]
        ):
    """Raise failure if outside min/max voxel range"""

    n = int((vol!=0).sum())
    if not min_voxels <= n <= max_voxels:
        raise ValueError(f"{label}: {n} voxels is outside range. Re-evaluate whether this scan should be used.")


def normalize_image(vol, clip_range=params["preprocessing"]["clip_range"]):
    """Percentile clip preprocessing on brain image. Scales to 0,1 but leaves originally 0 voxels at 0 (without scaling)"""
    brain = vol != 0
    low, high = np.percentile(vol[brain], clip_range)
    out = (np.clip(vol, low, high) - low) / (high - low)
    out[~brain] = 0

    return out.astype(np.float32)
