import argparse

from msann.config import Config, global_seed, params
from msann.data import make_pretrain_loaders
from msann.model import build_unet, fit


# TODO: do i want to add other modes besides full pretraining? maybe for function testing?
def main(argv=None, cfg=None):
    """Arg Parser for terminal commands to run training"""

    p=params["pretrain"]

    ap = argparse.ArgumentParser(description="Base Model Pre-training")
    ap.add_argument("--mode", choices=["train"], default="train")
    ap.add_argument("--run-name", default="pretrain")
    ap.add_argument("--max_epochs", type=int, default=p["max_epochs"])
    # Resumes an old run.
    # If modify old, make this run name the same.
    # If you want to save continuation to new location (and save old), make this different than run name
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--workers", type=int, default=p["num_workers"])
    # For potential testing
    ap.add_argument("--limit-batches", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = cfg or Config()
    global_seed(cfg.seed)
    device = cfg.device()

    # data loaders
    train_dl, val_dl = make_pretrain_loaders(cfg, batch_size=p["batch_size"], num_workers=args.workers, augment=args.mode != "overfit")

    # model
    model = build_unet()

    # placeholder for potential other run modes
    if args.mode == "overfit":
        print("")
    # full pretraining default
    else:
        fit(model, train_dl, val_dl, cfg, args.run_name, args.max_epochs, resume_from=args.resume_from, limit_batches=args.limit_batches)



if __name__ == "__main__":
    main()