import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from msann.config import Config, global_seed, params
from msann.degradation import Condition, apply_condition, conditions_from_params
from msann.evaluation import footprint_region_sens, predict_probs, scan_slices
from msann.finetune import fine_tune, load_baseline, load_pretrained, patient_timepoints, run_seed


def condition_footprints(cfg, pid, baseline_tp):

    mask = np.load(Path(cfg.cache_dir) / f"{pid}_{baseline_tp}_mask.npy")
    out = {}

    for c in conditions_from_params(params["conditions"]):

        if c.deg_type == "regular":
            continue

        res = apply_condition(np.moveaxis(mask, 0, 2), c)
        out[c.cond_id] = np.ascontiguousarray(np.moveaxis(res.footprint, 2, 0))

    return out


def main(argv=None):

    ap = argparse.ArgumentParser(description="fine-tuning scoring on footprint")
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", nargs="+")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=1000)
    ap.add_argument("--dice-target", type=float, default=2)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--eval-epochs", type=int, nargs="+", required=True)
    args = ap.parse_args(argv)

    cfg = Config()
    global_seed(cfg.seed)
    device = cfg.device()
    cache = Path(cfg.cache_dir)

    ft = {k: v for k, v in {"max_epochs": args.max_epochs, "patience": args.patience,
                            "dice_target": args.dice_target, "lr": args.lr}.items() if v is not None}
    threshold = (params["finetune"] | ft)["threshold"]
    pads = params["evaluation"]["footprint_region_pads"]

    pts = pd.read_csv(Path(cfg.splits_dir) / "experiment_patients.csv")["patient_id"].tolist()
    pts = [p for p in pts if not args.patients or p in args.patients]

    rows = []
    for pid in pts:

        tps = patient_timepoints(cfg, pid)
        data = load_baseline(cfg, pid, Condition("regular"), device, baseline_tp=tps[0])
        model = load_pretrained(args.pretrained, device)
        fps = condition_footprints(cfg, pid, tps[0])

        def on_checkpoint(epoch, snapshot, info, pid=pid, tps=tps, fps=fps):

            for tp in tps[1:]:
                key = f"{pid}_{tp}"
                pred = predict_probs(snapshot, cache, key, scan_slices(cache, key), device) > threshold
                truth = np.load(cache / f"{key}_mask.npy") > 0
                dice = 2 * (pred & truth).sum() / max(pred.sum() + truth.sum(), 1)

                for ref_id, fp in fps.items():
                    r = footprint_region_sens(pred, truth, fp > 0, pads)
                    r.update(patient_id=pid, timepoint=tp, epoch=epoch, best_epoch=info["best_epoch"], ref_cond_id=ref_id, dice_check=float(dice))
                    rows.append(r)

        fine_tune(model, data, ft=ft, seed=run_seed(cfg.seed, f"{pid}__regular"),
                  eval_epochs=args.eval_epochs, on_checkpoint=on_checkpoint)
        print(f"done with {pid}", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)




if __name__ == "__main__":
    main()
