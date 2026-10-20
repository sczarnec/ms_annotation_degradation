from msann.config import Config
from msann.data import build_cache, build_manifest


def main():
    cfg = Config()
    manifest = build_manifest(cfg.data_root)
    pretrain = manifest[manifest["role"]=="pretrain"]
    index = build_cache(pretrain, cfg.data_root, cfg.cache_dir)


if __name__ == "__main__":
    main()