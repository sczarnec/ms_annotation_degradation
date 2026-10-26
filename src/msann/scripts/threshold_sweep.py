import argparse
import numpy as np
import pandas as pd
import torch

from msann.config import Config, params
from msann.data import make_pretrain_loaders
from msann.finetune.loop import load_pretrained
from msann.model.train import dice_from_counts, sample_counts, sensititivy_from_counts


default_thresholds = [round(float(t), 2) for t in np.arange(0.1, 0.91, 0.05)]

def main():
    """
    This checks which threshold we should use for experimental
    
    This runs on pretraining validation set after pretraining
    """

    ap = argparse.ArgumentParser(description = "Threshold testing on pretrained validation fold")
    ap.add_argument("--run_name", default="pretrain")
    ap.add_argument("--thresholds", type=float, nargs="+", default=default_thresholds)
    args = ap.parse_args()

    cfg = Config()
    device = cfg.device()
    p = params["pretrain"]
    orig_dim = params["dataset"]["orig_dim"]

    # valid fold load; no augment on valid
    _, val_dl = make_pretrain_loaders(cfg, batch_size=p["batch_size"], num_workers=0, augment=False)
    model = load_pretrained(cfg.checkpoint_dir / args.run_name / "best.pt",device).eval()

    # sum tp/fp/fn from scans (per threshold metrics)
    counts = {t: {} for t in args.thresholds}

    with torch.no_grad():
        for batch in val_dl:
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            # one inference step then use preds to score at each threshold
            logits = model(x)
            for t in args.thresholds:
                c = sample_counts(logits, y, orig_dim, t)
                for pid, tp, row in zip(batch["patient_id"], batch["timepoint"], c):
                    k = f"{pid}_{tp}"
                    counts[t][k] = counts[t].get(k,0) + row

    # dice and sens per scan then mean across
    rows = []
    for t in args.thresholds:
        dice = [dice_from_counts(c) for c in counts[t].values()]
        sens = [sensititivy_from_counts(c) for c in counts[t].values()]
        rows.append({"threshold": t, "dice": float(np.mean(dice)), "sens": float(np.nanmean(sens))})


    df = pd.DataFrame(rows)
    df["dice_gap"] = df["dice"].max() - df["dice"]
    df["n_scans"] = len(counts[args.thresholds[0]])
    df["run_name"] = args.run_name

    out_dir = cfg.output_root / "threshold_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.run_name}_threshold_sweep.csv"
    df.to_csv(out_path, index=False)

    print(df.round(4).to_string(index=False))
    print(f"best Dice threshold was {df.loc[df['dice'].idxmax(), 'threshold']}")





if __name__ == "__main__":
    main()
