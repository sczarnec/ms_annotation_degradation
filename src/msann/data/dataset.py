from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from msann.data.preprocessing import check_brain_voxels, load_volume, normalize_image
from msann.config import params


def scan_key(row):
    """Unique ID builder for scans"""
    tp=row["timepoint"]
    return f"{row['patient_id']}_{'single' if pd.isna(tp) else tp}"


def build_cache(manifest, data_root, cache_dir, slice_min_threshold = params["dataset"]["slice_min_threshold"], axial_axis = params["dataset"]["axial_axis"], brain_modalties=params["manifest"]["brain_modalities"]):
    """Normalize and store arrays (axial slices)"""

    data_root, cache_dir = Path(data_root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    other_axes = tuple(a for a in range(3) if a != axial_axis)


    rows = []
    for id, r in manifest.iterrows():
        key = scan_key(r)
        raw = {m: load_volume(data_root / r[f"{m}_path"]) for m in brain_modalties}
        for m, vol in raw.items():
            check_brain_voxels(vol, f"{key} {m}")
        mask = load_volume(data_root / r["mask_path"]) > 0

        brain_per_slice = (raw["flair"] != 0).sum(axis=other_axes)
        lesion_per_slice = mask.sum(axis=other_axes)
        kept_slices = ((brain_per_slice > 0) & (brain_per_slice >= slice_min_threshold * brain_per_slice.max())) | (lesion_per_slice > 0)

        img = np.stack([normalize_image(raw[m]) for m in brain_modalties], axis=0)
        np.save(cache_dir / f"{key}_img.npy", np.moveaxis(img, 3, 0).astype(np.float16))
        np.save(cache_dir / f"{key}_mask.npy", np.moveaxis(mask, 2, 0).astype(np.uint8))

        for z in np.flatnonzero(kept_slices):
            rows.append({"key":key, "patient_id": r["patient_id"], "timepoint": "single" if pd.isna(r["timepoint"]) else r["timepoint"], "z": int(z), "lesion_voxels": int(lesion_per_slice[z])})

    index = pd.DataFrame(rows)
    index_path = cache_dir / "slice_index.csv"
    if index_path.exists():
        old = pd.read_csv(index_path)
        index = pd.concat([old[~old["key"].isin(index["key"].unique())],index],ignore_index=True)
    index.to_csv(index_path,index=False)

    return index


def _pad(arr, pad_to=params["dataset"]["pad_dim"]):
    pad_h, pad_w = pad_to[0] - arr.shape[-2], pad_to[1] - arr.shape[-1]
    return np.pad(arr, [(0,0)]*(arr.ndim - 2) + [(0,pad_h), (0,pad_w)])



class SliceDataset(Dataset):
    """Class to store the slices from caching. Used in data loading process."""


    def __init__(self, index, cache_dir, transform=None, pad_to=params["dataset"]["pad_dim"]):

        self.index=index.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.transform = transform
        self.pad_to = pad_to
        self._open = {}


    def __len__(self):
        return len(self.index)

    def _arrays(self, key):
        if key not in self._open:
            self._open[key] = (
                np.load(self.cache_dir / f"{key}_img.npy", mmap_mode="r"),
                np.load(self.cache_dir / f"{key}_mask.npy", mmap_mode="r")
            )

        return self._open[key]


    def __getitem__(self, i):
        r = self.index.iloc[i]
        img_mm, msk_mm = self._arrays(r["key"])
        z=int(r["z"])

        sample = {
            "image": torch.from_numpy(_pad(np.asarray(img_mm[z], dtype=np.float32), self.pad_to)),
            "label": torch.from_numpy(_pad(np.asarray(msk_mm[z], dtype=np.float32)[None], self.pad_to)),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        sample["patient_id"] = r["patient_id"]
        sample["timepoint"] = r["timepoint"]
        sample["z"] = z

        return sample


def pretrain_augmentations():
    """Use monai package to augment dataset"""

    from monai.transforms import (
        Compose, Rand2DElasticd, RandAdjustContrastd, RandAffined, RandFlipd, RandGaussianNoised, RandScaleIntensityd, RandShiftIntensityd,
    )

    keys = ["image", "label"]

    modes = ("bilinear", "nearest")

    return Compose([
        RandFlipd(keys=keys, prob=.5, spatial_axis=0),
        RandAffined(keys=keys, prob=.5, rotate_range=.21, translate_range=(10,10),
                    scale_range=(.07,.07), mode=modes, padding_mode="zeros"),
        Rand2DElasticd(keys=keys, prob=.2, spacing=(20,20), magnitude_range=(1,3), mode=modes, padding_mode="zeros"),
        RandScaleIntensityd(keys="image", factors=.1, prob=.5),
        RandShiftIntensityd(keys="image", offsets=.05, prob=.5),
        RandAdjustContrastd(keys="image",gamma=(.7,1.5),prob=.3),
        RandGaussianNoised(keys="image", prob=.3, std=.02)
    ])




def make_pretrain_loaders(cfg, batch_size=16, num_workers=0, augment=True):
    """Build loaders by reading the data and applying the SliceDataset class"""

    pool = pd.read_csv(cfg.splits_dir / "pretrain_pool.csv")
    index = pd.read_csv(cfg.cache_dir / "slice_index.csv")
    train_ids = set(pool.loc[pool["fold"]=="train", "patient_id"])
    val_ids = set(pool.loc[pool["fold"]=="val", "patient_id"])

    train_df = SliceDataset(index[index["patient_id"].isin(train_ids)], cfg.cache_dir,transform=pretrain_augmentations() if augment else None)
    val_df = SliceDataset(index[index["patient_id"].isin(val_ids)], cfg.cache_dir)

    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(train_df, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers, generator=g)
    val_dl = DataLoader(val_df, batch_size=batch_size, shuffle=False, num_workers=num_workers)


    return train_dl, val_dl