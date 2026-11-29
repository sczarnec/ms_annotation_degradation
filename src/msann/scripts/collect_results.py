from pathlib import Path

from msann.config import Config
from msann.experiment import collect_epoch_results, collect_results


def main(cfg=None):
    """Goes thru ever completed run id folder and stacks into one result table"""

    cfg = cfg or Config()

    res=collect_results(cfg)

    path = Path(cfg.output_root) / "results.csv"

    res.to_csv(path,index=False)

    # epoch level evals
    by_epoch = collect_epoch_results(cfg)
    if len(by_epoch):
        by_epoch.to_csv(Path(cfg.output_root) / "results_by_epoch.csv", index=False)

    return res


if __name__ == "__main__":

    main()