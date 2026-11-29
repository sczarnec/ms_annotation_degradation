import json
from pathlib import Path
import numpy as np
import pandas as pd

from msann.config import params
from msann.experiment.runner import finished_runs



def _numbers(d):
    """keep only real numbers, dropping strings NaN Nones and else"""

    out = {}
    for k, v in d.items():
        # bool same as int
        if isinstance(v, bool):
            continue
        if not isinstance(v, (int, float, np.integer,np.floating)):
            continue
        if np.isfinite(v):
            out[k] = float(v)

    return out



def log_to_mlflow(cfg):
    import mlflow

    # init sqlite data base (in windows) and track experiment
    uri = f"sqlite:///{(Path(cfg.output_root).resolve() / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(params["runner"]["experiment_name"])

    # if nothing logged yet, dont skip anything
    existing = mlflow.search_runs()
    seen = set(existing["tags.run_id"].dropna()) if "tags.run_id" in existing else set()

    # loop thru run folders
    added = 0
    for d in finished_runs(cfg):
        info = json.loads((d / "info.json").read_text())
        meta = info["meta"]
        summary = info["summary"]
        record = info["record"]

        # skips those already recorded
        if meta["run_id"] in seen:
            continue

        followups = pd.read_csv(d / "followups.csv")

        # params: meta info, minus the stuff already stored as tags. ft settings get their own prefix
        tagged = ("ft", "run_id", "patient_id", "cond_id", "kind")
        run_params = {k: str(v) for k, v in meta.items() if k not in tagged}
        ft_params = {f"ft_{k}": str(v) for k, v in meta["ft"].items()}

        # mean of the followup metrics across timepoints (skip a column if its all NaN)
        mean_cols = ["dice", "sensitivity", "precision", "avd", "avd_pred", "vol_diff_signed",
                    "les_sens", "les_sens_10", "les_fdr", "new_vox_sens",
                    "ftpr_region_sens", "ftpr_region_sens_pad0", "ftpr_region_sens_pad2", "ftpr_region_sens_pad4"]
        fu_means = {}
        for c in mean_cols:
            if c in followups.columns and followups[c].notna().any():
                fu_means[f"fu_mean_{c}"] = float(np.nanmean(followups[c]))

        with mlflow.start_run(run_name=meta["run_id"]):
            # set the tags for this run
            mlflow.set_tags({"run_id": meta["run_id"],
                             "patient_id": meta["patient_id"],
                             "cond_id": meta["cond_id"],
                             "kind": meta["kind"],
                             "stop_reason": str(summary.get("stop_reason", "-"))})

            mlflow.log_params({**run_params, **ft_params})
            # metrics merged to one dict
            mlflow.log_metrics({**_numbers(summary), **_numbers(record), **fu_means})

            # logs curves of training history
            if (d / "history.csv").exists():
                for row in pd.read_csv(d / "history.csv").itertuples():
                    mlflow.log_metrics(_numbers({"train_loss": row.train_loss, "dice_train_label": row.dice_train_label,
                                                 "dice_clean_label": row.dice_clean_label}), step=int(row.epoch))

        added +=1


    # return how many runs we added
    print(f" added {added} runs")
    return added