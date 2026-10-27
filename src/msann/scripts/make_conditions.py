import pandas as pd

from msann.config import Config, params
from msann.degradation import build_condition_table, conditions_from_params

def main(cfg=None):
    """Read in experimental patients, create conditions, build condition table, and return"""

    cfg = cfg or Config()

    patients = pd.read_csv(cfg.splits_dir / "experiment_patients.csv")["patient_id"].tolist()
    conditions = conditions_from_params(params["conditions"])
    table = build_condition_table(patients, conditions)

    table.to_csv(cfg.splits_dir / "conditions.csv", index=False)

    return table


if __name__ == "__main__":
    main()