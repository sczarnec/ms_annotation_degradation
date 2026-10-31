from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

from msann.config import params
from msann.degradation import Condition
from msann.evaluation import (
    evaluate_scan,
    predict_probs,
    compress_probs,
    scan_slices,
)
from msann.finetune.data import (
    load_baseline
)
from msann.finetune.loop import (
    fine_tune,
    load_pretrained,
    run_seed,
)



@dataclass
class RunResult:
    """Class for result of run info. Everything from fine tuning to inference to evaluation to masks"""

    # id (pid, and condition)
    run_id: str
    # degradation condition info
    record: dict
    # fine tune meta summary
    summary: dict
    # fine tune per epoch info
    history: pd.DataFrame
    # followup evals
    followups: pd.DataFrame
    # binary mask preds
    predictions: dict = field(default_factory=dict)
    # compressed probs (optional)
    probs: dict = field(default_factory=dict)
    # degraded mask
    corrupted_mask: np.ndarray | None=None
    # model weights (if stored)
    model_state: dict | None = None
    # epoch evals results 
    checkpoint_followups: pd.DataFrame | None = None



def patient_timepoints(cfg, pid):
    """Splits patient timepoints. First will be used for fine tuning"""

    # read experiment patient csv and find the patient
    df = pd.read_csv(Path(cfg.splits_dir) / "experiment_patients.csv")
    row = df[df["patient_id"] == pid]
    if row.empty:
        raise ValueError("patient not in here")

    # return the patients timepoints as a list
    return row.iloc[0]["timepoints"].split(",")



def evaluate_followups(model, cfg, pid, timepoints, device, baseline_truth, footprint, keep_probs=False, threshold=None):
    """Inference on T2+ followup timepoints for a patient"""

    # params and cache dir
    threshold = params["finetune"]["threshold"] if threshold is None else threshold
    cache = Path(cfg.cache_dir)

    rows = []
    preds = {}
    probs = {}
    # for each timepoint in the followups (idx 1+)
    for tp in timepoints[1:]:

        key = f"{pid}_{tp}"
        # predict probs for the patient, make binary
        prob = predict_probs(model, cache, key, scan_slices(cache, key), device)
        # NOTE: threshold determined from threshold sweep
        pred = prob > threshold
        # load the real mask
        truth = np.load(cache / f"{key}_mask.npy") > 0
        
        # compute all eval metrics
        m = evaluate_scan(pred, truth, baseline_truth=baseline_truth, footprint=footprint)
        m.update(patient_id=pid, timepoint=tp)

        # return eval df, binary predictions, and probs (if we wanna keep)
        rows.append(m)
        preds[tp] = pred.astype(np.uint8)

        if keep_probs:
            probs[tp]= compress_probs(prob)

    return pd.DataFrame(rows), preds, probs



def run_condition(cfg, pid, condition, pretrained_path, device=None, ft=None, keep_probs=None, keep_model=False, log=None, eval_epochs=None):
    """Per experiment/patient Function"""

    # init device, id, timepoints for 
    device = device or cfg.device()
    run_id = f"{pid}__{condition.cond_id}"
    tps = patient_timepoints(cfg, pid)

    # load first time point
    data = load_baseline(cfg, pid, condition, device, baseline_tp=tps[0])
    # load pretrained model
    model = load_pretrained(pretrained_path, device)

    threshold = (params["finetune"] | (ft or {}))["threshold"]

    # epoch level evals
    checkpoint_rows = []
    def on_checkpoint(epoch, snapshot, info):
        
        f, _, _ = evaluate_followups(
            snapshot, cfg, pid, tps, device, baseline_truth=data.mask_true > 0, footprint=data.footprint > 0, keep_probs=False, threshold=threshold
        )
        f.insert(1, "cond_id", condition.cond_id)
        f.insert(2, "epoch", epoch)
        # what best epoch the results come from (nmot always last)
        f["best_epoch"] = info["best_epoch"]
        f["best_dice_train_label"] = info["best_dice"]
        
        checkpoint_rows.append(f)

    # fine tune
    model, history, summary = fine_tune(model, data, ft=ft, seed=run_seed(cfg.seed, run_id), log=log, eval_epochs=eval_epochs, on_checkpoint=on_checkpoint if eval_epochs else None)

    # evaluate followup scans for patient
    followups, preds, probs = evaluate_followups(
        model, cfg, pid, tps, device, baseline_truth=data.mask_true > 0, footprint=data.footprint > 0,
        keep_probs = keep_probs, threshold = threshold
    )
    # add condition id to eval dict
    followups.insert(1, "cond_id", condition.cond_id)

    # keep model weights if we specify
    model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if keep_model else None

    # return run result data
    result = RunResult(run_id=run_id,
                       record=data.record,
                       summary=summary,
                       history=history,
                       followups=followups,
                       predictions=preds,
                       probs=probs,
                       corrupted_mask=data.mask_corrupted,
                       model_state=model_state,
                       checkpoint_followups=pd.concat(checkpoint_rows, ignore_index=True) if checkpoint_rows else None)

    return result



def run_floor(cfg, pid, pretrained_path, device=None, keep_probs=False):
    """Inference on followups from just pretrained model"""

    device = device or cfg.device()
    cache = Path(cfg.cache_dir)

    # load timepoints 
    tps = patient_timepoints(cfg, pid)

    # mask load
    baseline_truth = np.load(cache / f"{pid}_{tps[0]}_mask.npy") > 0
    # pretrained model load
    model = load_pretrained(pretrained_path, device)

    # evaluate the followup scans
    followups, preds, probs = evaluate_followups(model, cfg, pid, tps, device, baseline_truth=baseline_truth, footprint=None, keep_probs=keep_probs)
    followups.insert(1, "cond_id", "floor")

    # return the run result
    result = RunResult(run_id=f"{pid}__floor",
                       record={},
                       summary={},
                       history=pd.DataFrame(),
                       followups=followups,
                       predictions=preds,
                       probs=probs)


    return result



