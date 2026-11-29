import argparse
import sys

from msann.config import Config, global_seed

from msann.experiment import run_all


def main(argv=None, cfg=None):

    # add arg parser
    ap = argparse.ArgumentParser(description="Run fine tuning experiments and save")
    # path to pretrained checkpoint
    ap.add_argument("--pretrained", required=True)
    # if present then just run floor. else run the finetunings
    ap.add_argument("--floor", action="store_true")
    # specific patients to run? default is all running
    ap.add_argument("--patients", nargs="+")
    # condition ids to run. defaults to all
    ap.add_argument("--conds", nargs="+")
    # cap on runs to attempt in session
    ap.add_argument("--limit", type=int)
    # save probs and weights?
    ap.add_argument("--save-probs", action="store_true", default=None)
    ap.add_argument("--save-weights", action="store_true", default=None)
    # override fine tuning params?
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--min-delta", type=float)
    ap.add_argument("--dice-target", type=float)
    ap.add_argument("--lr", type=float)
    # freeze batch norm for fine tuning option
    ap.add_argument("--freeze-bn", action="store_true", default=None)
    # epoch level evals
    ap.add_argument("--eval-epochs", type=int, nargs="+")

    # parse args
    args = ap.parse_args(argv)


    cfg = cfg or Config()
    global_seed(cfg.seed)

    # fine tuning overriding
    ft = {k: v for k, v in {"max_epochs": args.max_epochs, "patience": args.patience,"min_delta": args.min_delta, "dice_target": args.dice_target, "lr": args.lr, "freeze_bn": args.freeze_bn}.items() if v is not None}

    # finally, run the entire experimental session
    return run_all(cfg, args.pretrained, patients=args.patients, conds= args.conds, floor=args.floor, limit=args.limit,
                   ft=ft, save_probs=args.save_probs, save_weights=args.save_weights, eval_epochs=args.eval_epochs)



# failure returns status 1, succeeds then 0
if __name__ == "__main__":
    sys.exit(1 if main()["failed"] else 0)