from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from msann.data.dataset import _pad
from msann.degradation import apply_condition
from msann.evaluation.predict import scan_slices



@dataclass
class BaselineData:

    """Container of image and mask volumes and info for fine tuning"""

    # scan name
    key: str
    # slice numbers for train
    z: np.ndarray
    # input images as tensor
    x: torch.Tensor
    # annotation mask (possibly degraded) as tensor
    y: torch.Tensor
    # uncorrupted annotation mask labels
    y_true: torch.Tensor
    # true mask for metric evals (as array)
    mask_true: np.ndarray
    # corrupted mask for metric evals (as array)
    mask_corrupted: np.ndarray
    # degradaded voxels
    footprint: np.ndarray
    # info dict of the annotation
    record: dict


def load_baseline(cfg, pid, condition, device, baseline_tp = "T1"):

    """Apply conditions of the degradation and keep in memory"""

    # scan key, finds cached image
    key = f"{pid}_{baseline_tp}"
    cache = Path(cfg.cache_dir)
    # slice list from index csv
    z = scan_slices(cache, key)
    # load slices from disk (just mapped, loaded when indexed)
    img = np.load(cache / f"{key}_img.npy", mmap_mode = "r")
    # load masks too
    mask_cache = np.load(cache / f"{key}_mask.npy")

    # use axial axis and apply the degradation condition
    mask_corrupted_raw = apply_condition(np.moveaxis(mask_cache, 0, 2), condition)
    mask_corrupted = np.ascontiguousarray(np.moveaxis(mask_corrupted_raw.mask, 2, 0))
    footprint = np.ascontiguousarray(np.moveaxis(mask_corrupted_raw.footprint, 2, 0))

    # stack slices as torch tensor
    def stack(fn):
        return torch.from_numpy(np.stack([fn(int(i)) for i in z]))

    # stack these slices, padding each one. do this for image, degraded mask, and original mask
    x = stack(lambda i: _pad(np.asarray(img[i], dtype=np.float32))).to(device)
    y = stack(lambda i: _pad(mask_corrupted[i].astype(np.float32)[None])).to(device)
    y_true = stack(lambda i: _pad(mask_cache[i].astype(np.float32)[None])).to(device)

    # output results as baseline data class
    output = BaselineData(key=key, z=z, x=x, y=y, y_true=y_true, mask_true=mask_cache, mask_corrupted=mask_corrupted, footprint=footprint, record=mask_corrupted_raw.record)

    return output