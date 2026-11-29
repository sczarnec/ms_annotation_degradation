import os
import random
from dataclasses import dataclass, field
from pathlib import Path
import yaml

import numpy as np
import torch

def _env_path(name: str,default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()

@dataclass
class Config:
    data_root: Path = field(default_factory=lambda: _env_path(
        "MSANN_DATA_ROOT", "data/raw/extracted/MSLesSegData"
    ))
    output_root: Path = field(default_factory=lambda: _env_path(
        "MSANN_OUTPUT_ROOT", "outputs"
    ))
    splits_dir: Path = Path("data/splits")
    cache_dir: Path = Path("data/cache")
    seed: int = 8190

    @property
    def train_dir(self) -> Path:
        return self.data_root / "train"

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_root / "checkpoints"

    @property
    def log_dir(self) -> Path:
        return self.output_root / "logs"

    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def global_seed(seed: int) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)

with open(Path(__file__).resolve().parent / "params.yaml") as f:
    params = yaml.safe_load(f)

with open(Path(__file__).resolve().parent / "analysis_params.yaml") as f:
    analysis_params = yaml.safe_load(f)

