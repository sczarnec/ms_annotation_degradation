import argparse

from msann.config import Config, global_seed, params
from msann.data import make_pretrain_loaders, make_overfit_loader
from msann.model import build_unet, fit


# TODO: do i want to add other modes besides full pretraining? maybe for function testing?
def main(argv=None, cfg=None):
    """Arg Parser for terminal commands to run training"""

    p=params["pretrain"]

    ap = argparse.ArgumentParser(description="Base Model Pre-training")
    ap.add_argument("--mode", choices=["train", "overfit"], default="train")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max_epochs", type=int, default=p["max_epochs"])
    # Resumes an old run.
    # If modify old, make this run name the same.
    # If you want to save continuation to new location (and save old), make this different than run name
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--workers", type=int, default=p["num_workers"])
    # For potential testing
    ap.add_argument("--limit-batches", type=int, default=None)

    ## Overfit mode
    # number of lesion slices for training set
    ap.add_argument("--overfit-n", type=int, default=32)
    # stops when we reach this dice
    ap.add_argument("--target-dice", type=float, default=0.95)

    args = ap.parse_args(argv)

    cfg = cfg or Config()
    global_seed(cfg.seed)
    device = cfg.device()


    # pull run name
    run_name = args.run_name or ("overfit" if args.mode == "overfit" else "pretrain")

    # data loaders
    if args.mode == "overfit":
        train_dl, val_dl = make_overfit_loader(cfg, n_slices=args.overfit_n, batch_size=p["batch_size"], num_workers=args.workers)
        # training stops when target reached
        overfit_params = {"patience": args.max_epochs, "target_dice": args.target_dice}
    else:
        train_dl, val_dl = make_pretrain_loaders(cfg, batch_size=p["batch_size"], num_workers=args.workers)
        overfit_params = {}

    # load model and fit
    model = build_unet()
    fit(model, train_dl, val_dl, cfg, run_name, args.max_epochs, resume_from=args.resume_from, limit_batches=args.limit_batches, **overfit_params)



if __name__ == "__main__":
    main()