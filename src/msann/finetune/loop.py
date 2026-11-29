import copy
import time
import zlib
import pandas as pd
import torch

from msann.config import params
from msann.model import build_unet
from msann.model.train import create_loss, dice_from_counts, sample_counts


def run_seed(base_seed, run_id):
    """Create random seed per run id (patient, condition) based on base seed"""
    # this was a suggestion to not use the same base seed for every patient, condition run
    # turns the runid (patient and condition combo) into a number and adds to the seed
    # makes each combo have a different seed but they are reproducible
    # the 2 ** 31 - 1 keeps in a reasonable range for torch
    return (int(base_seed) + zlib.crc32(run_id.encode())) % (2 ** 31 -1)



def load_pretrained(path, device):
    """Load pretrained model"""

    # load model and saved weights
    model = build_unet()
    model.load_state_dict(torch.load(path, map_location=device)["model"])

    return model.to(device)


# no gradient computations
@torch.no_grad()
def baseline_dice(model, data, threshold, batch=32):
    """Inference and metrics over experimental test batches"""

    # evaluate mode
    model.eval()

    # orig image dimensions
    orig_dim = params["dataset"]["orig_dim"]
    # initialize train and true tp, fp, fn
    metrics_train = torch.zeros(3, dtype=torch.long)
    metrics_true = torch.zeros(3, dtype=torch.long)

    # loop over inference data in batches
    for i in range(0, data.x.shape[0], batch):
        logits = model(
            data.x[i:i + batch]
        )
        # store metrics and sum across
        metrics_train += sample_counts(logits, data.y[i:i + batch], orig_dim, threshold).sum(0)
        metrics_true += sample_counts(logits, data.y_true[i:i+batch], orig_dim, threshold).sum(0)

    # return dice from these sample count metreics
    return dice_from_counts(metrics_train), dice_from_counts(metrics_true)




def fine_tune(model, data, ft=None, seed=0, log=None, eval_epochs=None, on_checkpoint=None):
    """Fine tune model on t1 for a patient"""

    # options to override params and log w inputs
    ft = params["finetune"] | (ft or {})
    log = log or (lambda *_: None)
    eval_epochs = set(eval_epochs or [])

    # detect device and store seed for reproducability
    device = data.x.device
    torch.manual_seed(seed)

    # initialize loss and optimizer
    loss_fn = create_loss()
    opt = torch.optim.Adam(model.parameters(), lr=ft["lr"], betas=(ft["beta"], .999))

    # create batch size. cant exceed the size of training set
    n = data.x.shape[0]
    batch_size = min(ft["batch_size"], n)

    # NOTE: we will select best threshold via a sweep on validation set after pretraining
    # This was determined to be the best approach. It avoids computing metrics at multiple thresholds and having to choose one as ground truth.
    # Also means we will probably not have to save our pred probs (if we are confident in out threshold)
    threshold = ft["threshold"]

    # inference from pretrained model on test data to start
    d_train, d_true = baseline_dice(model, data, threshold)

    # init history storage
    history = [{"epoch": 0, "train_loss": float("nan"), "dice_train_label": (d_train), "dice_clean_label": d_true, "seconds": 0.0}]
    # initialize pretrained performance as current best
    best = {"dice": d_train, "epoch": 0, "state": {k:v.detach().clone() for k, v in model.state_dict().items()}}

    # reference for patience. initialize other stuff here
    patience_ref = d_train
    no_improve = 0
    stop_reason = "max_epochs"
    t_start = time.time()

    # for each epoch
    for epoch in range(1, ft["max_epochs"] + 1):
        t0 = time.time()

        # train model torch
        model.train()
        # option to freeze batch norm for fine tuning
        if ft.get("freeze_bn", False):
            for m in model.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        # random order for slices
        perm = torch.randperm(n, device=device)

        total = 0.0
        nb = 0
        # for each batch
        # drop final batch if patrial
        for i in range(0, n-batch_size+1, batch_size):
            # random inices
            idx = perm[i:i+batch_size]
            # clear gradients
            opt.zero_grad(set_to_none=True)
            # compute loss and backprop
            loss = loss_fn(model(data.x[idx]), data.y[idx])
            loss.backward()
            opt.step()
            # store total loss
            total += loss.item()
            nb += 1

        # NOTE: we use one validation fold of 10 patients and 40 pateitns of training
        # We do not use CV
        # Although there are only 10 patients for our validation set, there are thousands of slices from this.
        # This is believed to be enough to test the pretrained model before turning to the experimental group
        # One weakness is that this group is our signal for early stopping of pretraining. However, this is still a relatively small part of the process and does not risk too much (other than our optimal stop being a few epochs off)
        # We also stratified split train/valid based on lesion volume. So, we tried to make the validation set as generalizable as possible
        # Overall, CV may provide slighy advantages to stopping decisions in our model, but the compute tradeoff is not close to worth it

        # compute dice
        d_train, d_true = baseline_dice(model, data, threshold)
        # append epoch to history
        history.append({"epoch": epoch, "train_loss": total/nb, "dice_train_label": (d_train), "dice_clean_label": d_true, "seconds": time.time()-t0})
        # print log of epoch
        log(f"epoch {epoch:3d}; loss {total / nb:.4f}; dice (deg) {d_train:.4f}; dice (clean) {d_true:.4f}; {history[-1]['seconds']:.1f}s")

        # save best if it changes
        if d_train > best["dice"]:
            # clone and detach keeps from overwriting best in next training history save
            best = {"dice": d_train, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}

        # score at levels of epochs if asked to
        if on_checkpoint is not None and epoch in eval_epochs:
            snapshot = copy.deepcopy(model)
            snapshot.load_state_dict(best["state"])
            on_checkpoint(epoch, snapshot, {"best_epoch": best["epoch"], "best_dice": best["dice"]})
            del snapshot

        # patience stoppage reset if better
        if d_train > patience_ref + ft["min_delta"]:
            patience_ref = d_train
            no_improve = 0
        # if not, keep increasing no improve tally
        else:
            no_improve += 1

        # stop if we reach dice target
        if d_train >= ft["dice_target"]:
            stop_reason = "target_completed"
            break
        # stop if we reach patience limit
        if no_improve >= ft["patience"]:
            stop_reason = "patience_limit"
            break


    # load best model state/weights
    model.load_state_dict(best["state"])

    history = pd.DataFrame(history)
    row = history[history["epoch"] == best["epoch"]].iloc[0]

    # run result info
    result = {
        "stop_reason": stop_reason,
        "epochs_run": int(history["epoch"].iloc[-1]),
        "best_epoch": int(best["epoch"]),
        "best_dice_train_label": float(best["dice"]),
        "dice_clean_label_at_best": float(row["dice_clean_label"]),
        "dice_before_finetune": float(history["dice_train_label"].iloc[0]),
        "n_train_slices": int(n),
        "seconds": time.time() - t_start,
    }

    return model, history, result