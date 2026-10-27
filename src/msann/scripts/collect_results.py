from pathlib import Path

from msann.config import Config
from msann.experiment import collect_results


def main(cfg=None):
    """Goes thru ever completed run id folder and stacks into one result table"""

    cfg = cfg or Config()

    res=collect_results(cfg)

    path = Path(cfg.output_root) / "results.csv"

    res.to_csv(path,index=False)

    return res


if __name__ == "__main__":

    main()