import numpy as np
import pandas as pd
from pathlib import Path
import yaml

from msann.config import Config, params
from msann.data import add_lesion_voxels, build_manifest



def _sort_pid(df):
    return df.sort_values("patient_id", key=lambda s: s.str[1:].astype(int)).reset_index(drop=True)



def assign_folds(pool, seed, val_ratio=params["data_prep"]["val_fraction"]):
    """Stratify by lesion sizes. Cut into blocks and pick one from each for validation"""

    rng = np.random.default_rng(seed)
    n_val = round(len(pool)*val_ratio)
    order = pool.sort_values("lesion_voxels").index.to_numpy()
    fold = pd.Series("train", index=pool.index)

    for block in np.array_split(order, n_val):
        fold[rng.choice(block)] = "val"

    return fold



def main(cfg=None):

    cfg = cfg or Config()

    manifest = build_manifest(cfg.data_root)
    manifest = add_lesion_voxels(manifest, cfg.data_root)

    experiment = manifest[manifest["role"]=="experiment"]
    pretrain = manifest[manifest["role"]=="pretrain"]

    exp_patients = _sort_pid(
        experiment.sort_values(["patient_id","timepoint"])
        .groupby("patient_id")
        .agg(n_timepoints=("timepoint", "nunique"),
            timepoints=("timepoint", ",".join),
            baseline_lesion_voxels=("lesion_voxels", "first")
        )
        .reset_index()
    )

    pretrain = _sort_pid(pretrain[["patient_id", "orig_split", "lesion_voxels"]].rename(columns={"orig_split": "source_split"}))
    pretrain["fold"] = assign_folds(pretrain, cfg.seed, params["data_prep"]["val_fraction"])


    cfg.splits_dir.mkdir(parents=True, exist_ok=True)
    exp_patients.to_csv(cfg.splits_dir / "experiment_patients.csv", index=False)
    pretrain.to_csv(cfg.splits_dir / "pretrain_pool.csv", index=False)

    return exp_patients, pretrain


if __name__ == "__main__":
    main()
    
