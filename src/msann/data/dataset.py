from pathlib import Path
import numpy as np
import pandas as pd
import torch
from monai.transforms import RandGaussianNoised
from torch.utils.data import DataLoader, Dataset
import yaml

from msann.data.preprocessing import check_brain_voxels, load_volume, normalize_image
from msann.config import params


def scan_key(row):
    """Unique ID builder for scans. Structured with pid and timepoint"""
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
        # Load raw MRI vols in (for non-mask slices)
        raw = {m: load_volume(data_root / r[f"{m}_path"]) for m in brain_modalties}
        # Check if scan is outside outlier range. Need to evaluate getting rid of it if it is
        for m, vol in raw.items():
            check_brain_voxels(vol, f"{key} {m}")
        # Load mask vol
        mask = load_volume(data_root / r["mask_path"]) > 0

        # We don't want empty scans
        # Non-zero flair is a proxy for having brain voxels. Need > 1% of brain voxels to keep
        # Also if there's a lesion, default keep too
        brain_per_slice = (raw["flair"] != 0).sum(axis=other_axes)
        lesion_per_slice = mask.sum(axis=other_axes)
        kept_slices = ((brain_per_slice > 0) & (brain_per_slice >= slice_min_threshold * brain_per_slice.max())) | (lesion_per_slice > 0)

        # Normalize and stack the three modalities (soon to be channels) on top of each other
        # Save out 
        img = np.stack([normalize_image(raw[m]) for m in brain_modalties], axis=0)
        np.save(cache_dir / f"{key}_img.npy", np.moveaxis(img, 3, 0).astype(np.float16))
        np.save(cache_dir / f"{key}_mask.npy", np.moveaxis(mask, 2, 0).astype(np.uint8))

        for z in np.flatnonzero(kept_slices):
            rows.append({"key":key, "patient_id": r["patient_id"], "timepoint": "single" if pd.isna(r["timepoint"]) else r["timepoint"], "z": int(z), "lesion_voxels": int(lesion_per_slice[z])})

    index = pd.DataFrame(rows)
    index_path = cache_dir / "slice_index.csv"
    # Keep old indices if we're just adding some
    # Save index out
    if index_path.exists():
        old = pd.read_csv(index_path)
        index = pd.concat([old[~old["key"].isin(index["key"].unique())],index],ignore_index=True)
    index.to_csv(index_path,index=False)

    return index


def _pad(arr, pad_to=params["dataset"]["pad_dim"]):
    """Pad the slices on the bottom and right"""
    # We do this because the original shape (182x218) doesn't cleanly half four times. Gotta pad
    pad_h, pad_w = pad_to[0] - arr.shape[-2], pad_to[1] - arr.shape[-1]
    return np.pad(arr, [(0,0)]*(arr.ndim - 2) + [(0,pad_h), (0,pad_w)])



class SliceDataset(Dataset):
    """Pytorch Dataset Class to store the slices from caching. Used in data loading process."""


    def __init__(self, index, cache_dir, transform=None, pad_to=params["dataset"]["pad_dim"]):

        # re-index data
        self.index=index.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        # Output of pretrain_augmentations() setup
        self.transform = transform
        self.pad_to = pad_to
        # stores what we've already opened
        self._open = {}

    # num slices
    def __len__(self):
        return len(self.index)

    # opens MRI and mask if not already
    def _arrays(self, key):
        if key not in self._open:
            self._open[key] = (
                np.load(self.cache_dir / f"{key}_img.npy", mmap_mode="r"),
                np.load(self.cache_dir / f"{key}_mask.npy", mmap_mode="r")
            )

        return self._open[key]


    def __getitem__(self, i):
        r = self.index.iloc[i]
        # maks mri and mask image
        img_mm, msk_mm = self._arrays(r["key"])
        # slice number in scan
        z=int(r["z"])

        # numpy actuall starts reading image data
        sample = {
            "image": torch.from_numpy(_pad(np.asarray(img_mm[z], dtype=np.float32), self.pad_to)),
            "label": torch.from_numpy(_pad(np.asarray(msk_mm[z], dtype=np.float32)[None], self.pad_to)),
        }

        # applies transform
        if self.transform is not None:
            sample = self.transform(sample)

        # add info
        sample["patient_id"] = r["patient_id"]
        sample["timepoint"] = r["timepoint"]
        sample["z"] = z

        return sample


class RandGaussianNoisedBrainOnly(RandGaussianNoised):
    """
    This guy just applies Rand Gaus noise to brain voxels

    The concern with the normal monai transformation was that it would add noise to zero voxels
    These are non-brain objects and could confuse the model
    So, we keep those zero and just apply noise to brain voxels

    """
    def __call__(self, data):
        orig = data[self.keys[0]]
        out = super().__call__(data)
        brain = (orig != 0).any(0, keepdim=True)
        out[self.keys[0]] = torch.where(brain, out[self.keys[0]], orig)

        return out


def pretrain_augmentations():
    """MONAI augmentations. To be added to transform arg in SliceDataset"""

    from monai.transforms import (
        Compose, Rand2DElasticd, RandAdjustContrastd, RandAffined, RandFlipd, RandScaleIntensityd, RandShiftIntensityd,
    )

    keys = ["image", "label"]

    modes = ("bilinear", "nearest")

    # NOTE: got rid of a couple of these for now after doing augmentation research
    # First, local warp runs the risk of deforming small lesion shapes too much. Commented out for now
    # Second, Random shift makes non-brain 0 voxels have values, which could confuse model. Also, probably not very important since already normalized
    return Compose([
        # Mirror
        RandFlipd(keys=keys, prob=.5, spatial_axis=0),
        # Rotation, translation, scale
        RandAffined(keys=keys, prob=.75, rotate_range=.21, translate_range=(10,10),
                    scale_range=(.07,.07), mode=modes, padding_mode="zeros"),
        # Local warp
        # Rand2DElasticd(keys=keys, prob=.2, spacing=(20,20), magnitude_range=(1,3), mode=modes, padding_mode="zeros"),
        # Image brightness x scalar
        RandScaleIntensityd(keys="image", factors=.1, prob=.5, channel_wise=True),
        # Shift image brightness by a constant
        # RandShiftIntensityd(keys="image", offsets=.05, prob=.5),
        # Intensities to a power
        RandAdjustContrastd(keys="image",gamma=(.85,1.15),prob=.2),
        # Random noise. I like this one a lot (scanner inconsistency proxy)
        RandGaussianNoisedBrainOnly(keys="image", prob=.3, std=.02, sample_std=False)
    ])




def make_pretrain_loaders(cfg, batch_size=16, num_workers=0, augment=True):
    """Build loaders by reading the data and applying the SliceDataset class"""

    # just pretrain patients
    pool = pd.read_csv(cfg.splits_dir / "pretrain_pool.csv")
    index = pd.read_csv(cfg.cache_dir / "slice_index.csv")
    train_ids = set(pool.loc[pool["fold"]=="train", "patient_id"])
    val_ids = set(pool.loc[pool["fold"]=="val", "patient_id"])

    aug = pretrain_augmentations()
    aug.set_random_state(seed=cfg.seed)

    train_df = SliceDataset(index[index["patient_id"].isin(train_ids)], cfg.cache_dir,transform=aug if augment else None)
    val_df = SliceDataset(index[index["patient_id"].isin(val_ids)], cfg.cache_dir)

    g = torch.Generator().manual_seed(cfg.seed)
    # Shuffle order for batches and drop last batch if undder 16 (too small)
    # MONAI data loader is faster w GPU. gives each worker random seed for augmentations
    from monai.data import DataLoader as MonaiDataLoader
    train_dl = MonaiDataLoader(train_df, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers, generator=g,
                               persistent_workers=num_workers > 0, pin_memory=torch.cuda.is_available())
    val_dl = DataLoader(val_df, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=num_workers > 0)


    return train_dl, val_dl



def make_overfit_loader(cfg, n_slices=32, batch_size=16, num_workers=0):
    """Smaller training set for test run that our pipeline works"""

    pool = pd.read_csv(cfg.splits_dir / "pretrain_pool.csv")
    index = pd.read_csv(cfg.cache_dir / "slice_index.csv")
    train_ids = set(pool.loc[pool["fold"]=="train", "patient_id"])

    # only slices with lesions. wanna make sure it picks those up nd not just negative background
    nonzero_mask = index["patient_id"].isin(train_ids) & (index["lesion_voxels"] > 0)
    pick = index[nonzero_mask]
    if n_slices < batch_size:
        raise ValueError("n slices need to be over batch size")
    if len(pick) < n_slices:
        raise ValueError("not enough slices available")

    ds = SliceDataset(pick.sample(n=n_slices, random_state=cfg.seed), cfg.cache_dir)

    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True,num_workers=num_workers, generator=g)
    eval_dl = DataLoader(ds, batch_size=batch_size, shuffle=False,num_workers=num_workers)

    return train_dl, eval_dl
