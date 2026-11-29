import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import traceback

from msann.config import params
from msann.degradation import Condition
from msann.finetune import run_condition, run_floor, run_seed


def runs_root(cfg):
    """Output root for these runs"""
    return Path(cfg.output_root) / "runs"

def _condition_from_row(r):
    """Helper to build condition class from a row"""

    level = None if pd.isna(r.level) else float(r.level)

    return Condition(r.deg_type, level)



def _jobs(cfg, patients, conds, floor):
    """Returns what conditions and patients we need for this run (essentially what experiments we are running)"""

    # if we're just doing pretrained model inference
    if floor:
        pts = pd.read_csv(Path(cfg.splits_dir) / "experiment_patients.csv")["patient_id"]
        # return a list, each patient being an item with a new runid
        return [(f"{p}__floor", p, None) for p in pts if not patients or p in patients]

    # read conditions info table and filter if necessary
    table = pd.read_csv(Path(cfg.splits_dir) / "conditions.csv")
    if patients:
        table = table[table["patient_id"].isin(patients)]
    if conds:
        table = table[table["cond_id"].isin(conds)]

    # return run id, pid, condition class, deg level for each row
    return [(r.run_id, r.patient_id, _condition_from_row(r)) for r in table.itertuples()]



def _save(d, res, meta, save_probs, save_weights):
    """Sub function to save out info"""

    # run folder
    d.mkdir(parents=True, exist_ok=True)

    # run settings stored
    info = {"meta": meta, "summary": res.summary, "record": res.record}
    # was failing. suggested this logic. numpy scalars unserializable
    (d / "info.json").write_text(json.dumps(info, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    res.followups.to_csv(d / "followups.csv", index=False)

    # evals at each epoch if we choose to
    if res.checkpoint_followups is not None:
        res.checkpoint_followups.to_csv(d / "followups_by_epoch.csv", index=False)

    # history if it was fine tuned run
    if len(res.history):
        res.history.to_csv(d / "history.csv", index=False)

    # corrupted mask if it was degraded
    if res.corrupted_mask is not None:
        np.savez_compressed(d / "corrupted_mask.npz", mask=res.corrupted_mask)

    # followup timepoint preds saved
    for tp, pred in res.predictions.items():
        np.savez_compressed(d / f"pred_{tp}.npz", pred=pred)

    # save pred probs if intended
    if save_probs:
        for tp, q in res.probs.items():
            np.savez_compressed(d / f"probs_{tp}.npz", probs=q)

    # sve weights if intended
    if save_weights and res.model_state is not None:
        torch.save({"model": res.model_state}, d / "weights.pt")

    # finished run marker written out
    (d / "done.json").write_text("{}")


def run_all(cfg,
            pretrained_path,
            patients=None,
            conds=None,
            floor=False,
            limit=None,
            ft=None,
            save_probs=None,
            save_weights=None,
            device=None,
            eval_epochs=None):
    """Function to run the entire run id (all experiments and stuff)"""

    # default saving probs and weights to params (prolly wont)
    save_probs = params["runner"]["save_probs"] if save_probs is None else save_probs
    save_weights = params["runner"]["save_weights"] if save_weights is None else save_weights
    device = device or cfg.device()

    # counters for experiment successes
    ran = skipped = failed = 0

    # 
    for run_id, pid, cond in _jobs(cfg, patients, conds, floor):

        # drectory
        d = runs_root(cfg) / run_id

        # continue if run/pid/cond finished
        # allows to rerun if something failed
        if (d / "done.json").exists():
            skipped+=1
            continue
        # run limit for session
        if limit is not None and ran + failed >= limit:
            break
        try:
            # floor run if no condition set
            if cond is None:
                res = run_floor(cfg, pid, pretrained_path, device=device, keep_probs=save_probs)
            # otherwise its the fine tune run
            else:
                res = run_condition(cfg, pid, cond, pretrained_path, device=device, ft=ft, keep_probs=save_probs, keep_model=save_weights, log=lambda s: print(s,flush=True), eval_epochs=eval_epochs)

            # save out info about the run
            meta = {"run_id": run_id, "patient_id": pid,
                    "cond_id": "floor" if cond is None else cond.cond_id,
                    "deg_type": "floor" if cond is None else cond.deg_type,
                    "level": None if cond is None else cond.level,
                    "kind": "floor" if cond is None else "finetune",
                    "seed": run_seed(cfg.seed, run_id),
                    "pretrained":str(pretrained_path),
                    "ft": params["finetune"] | (ft or {}),
                    "save_probs": bool(save_probs),
                    "save_weights": bool(save_weights),
                    "eval_epochs": sorted(eval_epochs) if eval_epochs and cond is not None else None,
            }
            # save everything out
            _save(d, res, meta, save_probs, save_weights)
        # add to failed list if failed. print what went wrong
        except Exception:
            failed += 1
            print(f"run {run_id} failed")
            traceback.print_exc()
            continue

        # add to ran list. print some logger info
        ran += 1
        print(f"[{ran}] {run_id}")
        print(f"{res.summary.get('stop_reason', '-')}")
        print(f"mean follow-up Dice {res.followups['dice'].mean():.3f}")
    return {"ran": ran, "skipped": skipped, "failed": failed}



def finished_runs(cfg):
    """Finds finished runs"""

    return sorted(p.parent for p in runs_root(cfg).glob("*/done.json"))


def collect_results(cfg):
    """Collect results of every level of run inside the session. Return the master result df"""

    frames = []
    # for each finished run
    for d in finished_runs(cfg):
        # load info, meta info, summary, and record
        info = json.loads((d / "info.json").read_text())
        meta = info["meta"]
        summary = info["summary"]
        record = info["record"]

        # adds run id to followup csvs
        f = pd.read_csv(d / "followups.csv")
        f.insert(0, "run_id", meta["run_id"])

        # adds meta data and fine tune summary info to followup csvs
        for k in ("kind", "deg_type", "level"):
            f[k] = meta[k]
        deg_info = {f"deg_{key}": val for key, val in record.items() if not isinstance(val, list)}
        for k, v in {**summary, **deg_info}.items():
            f[k] = v
        frames.append(f)

    # master results concatenated df
    conc = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return conc


def collect_epoch_results(cfg):
    
    frames = []
    for d in finished_runs(cfg):

        path = d / "followups_by_epoch.csv"
        if not path.exists():
            continue
        meta = json.loads((d / "info.json").read_text())["meta"]

        f = pd.read_csv(path)
        f.insert(0, "run_id", meta["run_id"])
        for k in ("kind", "deg_type", "level"):
            f[k] =  meta[k]

        frames.append(f)

    if frames:
        final = pd.concat(frames, ignore_index=True)
    else:
        final= pd.DataFrame()

    return final