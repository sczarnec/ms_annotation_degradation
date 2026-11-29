import numpy as np
import pandas as pd
from pathlib import Path
import yaml

from msann.config import Config, params
from msann.data import add_lesion_voxels, build_manifest, assign_folds



def _sort_pid(df):
    """Sort df by patient id"""
    return df.sort_values("patient_id", key=lambda s: s.str[1:].astype(int)).reset_index(drop=True)



def main(cfg=None):
    """Writes csvs that describe patient roles, splits, and info. Doesn't actually load MRI data or anything"""

    cfg = cfg or Config()

    manifest = build_manifest(cfg.data_root)
    manifest = add_lesion_voxels(manifest, cfg.data_root)
    manifest = assign_folds(manifest, cfg.seed)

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

    pretrain = _sort_pid(pretrain[["patient_id", "orig_split", "lesion_voxels", "fold"]].rename(columns={"orig_split": "source_split"}))

    # save out experiment and pretrain patients to different locations
    cfg.splits_dir.mkdir(parents=True, exist_ok=True)
    exp_patients.to_csv(cfg.splits_dir / "experiment_patients.csv", index=False)
    pretrain.to_csv(cfg.splits_dir / "pretrain_pool.csv", index=False)

    return exp_patients, pretrain


if __name__ == "__main__":
    main()
    
