from msann.config import Config
from msann.experiment.tracking import log_to_mlflow


# For logging experiments with mflow
if __name__ == "__main__":
    log_to_mlflow(Config())