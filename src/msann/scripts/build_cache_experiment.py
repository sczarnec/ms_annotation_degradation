from msann.config import Config
from msann.data import build_cache, build_manifest


def main(cfg=None):
    """Builds cache for experiment patients (fine tuning, experiment inference)"""

    cfg = cfg or Config()
    manifest = build_manifest(cfg.data_root)
    experiment = manifest[manifest["role"]=="experiment"]
    index = build_cache(experiment, cfg.data_root, cfg.cache_dir)


if __name__ == "__main__":
    main()

