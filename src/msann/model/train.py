import json
import os
import subprocess
import time
from itertools import islice
from pathlib import Path
import pandas as pd
import torch
from monai.losses import DiceCELoss
from torch.utils.data import default_collate

from msann.config import params


# NOTE: Dice CE loss chosen for all of our training
# Based on research, it seems like the consensus choice for segmentation models
# Some other alternatives exist but we want the most mainstream, stable loss function for our purposes
# After all, the purpose of this model is to keep everything constant other than annotation degredations
# It is best to have Dice CE as our consistent, valid loss. We don't want to experiment with that
def create_loss():
    """Dice + Cross Entropy loss"""
    # good to combine them both
    return DiceCELoss(sigmoid=True, batch=True)


def create_optimizer(model):
    p = params["pretrain"]

    # adam optimizer w learning and decay rates specified
    return torch.optim.Adam(model.parameters(), lr=p["lr"], betas= (p["beta"], .999))


def train_one_epoch(model, loader, loss_fn, opt, device, limit_batches=None):
    """
    One pass through training data
    Updates model weights along the way
    Returns average training loss at end
    """

    model.train()
    total, n = 0.0, 0

    # iterate batches. here, we pull each batch up to a limit (if needed)
    for batch in islice(loader,limit_batches):
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        # reset gradient to 0
        opt.zero_grad(set_to_none=True)
        # produce logits and compare to
        loss = loss_fn(model(x), y)
        # gradient computation
        loss.backward()
        # updates weights
        opt.step()
        total += loss.item() * x.size(0)
        n+= x.size(0)

    # return average loss per sample
    return total / n


def sample_counts(logits, label, orig_dim, threshold=.5):
    """Return metrics for the batch outputs"""
    h, w = orig_dim
    # turn logits into 0-1 prob range
    pred = torch.sigmoid(logits)[..., :h, :w] > threshold
    # predict binary label
    lab = label[..., :h, :w] > .5
    # sum by dims in case of mutliple channels (likely dont need)
    dims = (1,2,3)
    # compute metrics
    tp = (pred & lab).sum(dims)
    fp = (pred & ~lab).sum(dims)
    fn = (~pred & lab).sum(dims)
    return torch.stack([tp,fp,fn],dim=1).cpu()

def dice_from_counts(c):
    """Take sample_counts output and turn into Dice"""
    tp, fp, fn = (float(v) for v in c)

    denom = 2*tp+fp+fn
    return 2*tp / denom if denom > 0 else 1.0

def sensititivy_from_counts(c):
    """Take sample_counts output and turn into Sens (guard against low sens but high Dice bc of all pred negatives)"""
    tp, fp, fn = (float(v) for v in c)
    return tp / (tp+fn) if (tp+fn) > 0 else float("nan")


# turn off forward pass storage (no backprop needed)
@torch.no_grad()
def validate(model, loader, loss_fn, device, limit_batches=None):

    # eval mode now
    model.eval()

    orig_dim= params["dataset"]["orig_dim"]
    threshold = params["pretrain"]["threshold"]
    total, n, counts = 0.0, 0, {}

    for batch in islice(loader, limit_batches):
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        # logits from inference
        logits = model(x)
        # batch loss and metrics
        total += loss_fn(logits, y).item() * x.size(0)
        n+= x.size(0)
        c = sample_counts(logits, y, orig_dim, threshold)

        # store slice info and counts
        for pid, tp, row in zip(batch["patient_id"], batch["timepoint"], c):
            k=f"{pid}_{tp}"
            counts[k] = counts.get(k,0) + row

    # store dice and sens for each pid and timepoint combo (after all batches)
    dice = {k: dice_from_counts(c) for k, c in counts.items()}
    sens = {k: sensititivy_from_counts(c) for k, c in counts.items()}

    # return results metrics
    results = {
        "val_loss": total / n,
        "val_dice": float(pd.Series(dice).mean()),
        "val_sens": float(pd.Series(sens).mean()),
        "per_patient": pd.DataFrame({"dice":dice, "sensitivity": sens})
    }

    return results


def _interm_save(obj, path):
    """Safeguards compute error midway through write"""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# TODO: can we create feature that picks up where left off if we decide we wanna keep going? and saves to new run name?
def fit(model, train_dl, val_dl, cfg, run_name, max_epochs, resume=False, limit_batches=None):
    """Fit the model. Main training here."""

    p = params["pretrain"]
    device=cfg.device()
    # create directory with run name
    run_dir = Path(cfg.checkpoint_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)

    # init stuff
    loss_fn, opt = create_loss(), create_optimizer(model)
    state = {"epoch": 0, "best_dice": -1.0, "no_improve": 0, "history": []}

    # if we are picking up where we left off, load checkpoint state info
    last = run_dir / "last.pt"
    if resume and last.exists():

        ck= torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = {k: ck[k] for k in state}

    # save out run info
    info_path = run_dir / "run_info.json"
    # if we are resuming a run
    if resume and info_path.exists():
        info = json.loads(info_path.read_text())
        info.setdefault("resumes", []).append(
            {"at_epoch": state["epoch"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        )
    # if its a fresh run
    else:
        info = {
            "run_name": run_name,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seed": cfg.seed,
            "device": str(device),
            "torch": torch.__version__,
            "n_model_params": sum(q.numel() for q in model.parameters()),
            "n_train_slices": len(train_dl.dataset),
            "n_val_slices": len(val_dl.dataset),
            "params": params,
        }
    info_path.write_text(json.dumps(info,indent=2,default=str))

    # iterate over epochs
    for epoch in range(state["epoch"]+1,max_epochs+1):
        # keep record of time
        t0 = time.time()
        # train the epoch, record loss
        train_loss = train_one_epoch(model, train_dl, loss_fn, opt, device, limit_batches)
        # validation inference
        val = validate(model, val_dl, loss_fn, device, limit_batches)
        # metrics and info data
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["val_loss"],
            "val_dice": val["val_dice"],
            "val_sens": val["val_sens"],
            "seconds": time.time() - t0,
        }

        # add info to state's history
        state["history"].append(row)

        # did model improve?
        # if so, save its best dice
        improved = val["val_dice"] > state["best_dice"]
        if improved:
            state["best_dice"] = val["val_dice"]
            state["no_improve"] = 0
        else:
            state["no_improve"] += 1
        state["epoch"] = epoch

        # checkpoint in case of compute issue
        # checkpoint includes model weights and info state, optimizer state, epoch, best dice, early stopping, and history of metrics
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), **state}
        _interm_save(ck, last)

        # save if best epoch as well
        if improved:
            _interm_save(ck, run_dir / "best.pt")

        # history to csv
        pd.DataFrame(state["history"]).to_csv(run_dir / "metrics.csv", index=False)

        # early stopping criteria
        if state["no_improve"] >= p["patience"]:
            print(f"Stopping early. No dice improvement in {p['patience']} epochs")
            break


    hist = pd.DataFrame(state["history"])
    if len(hist):
        info.update({
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "epocs_run": int(state["epoch"]),
            "best_val_dice": float(state["best_dice"]),
            "best_epoch": int(hist.loc[hist["val_dice"].idxmax(),"epoch"]),
            "stopped_early": state["no_improve"]>=p["patience"],
            "total_train_seconds": float(hist["seconds"].sum()),
        })
        info_path.write_text(json.dumps(info,indent=2,default=str))

    return hist
