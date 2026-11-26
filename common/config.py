"""Tiny shared yaml config loader. Each script passes its own yaml path explicitly; --config
<path> on the command line overrides it. configs/base.yaml (shared defaults) is always merged in
first, with the dataset-specific file's own values taking precedence on conflict."""
import os
import sys

from omegaconf import OmegaConf


def load_config(default_path):
    config_path = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else default_path
    base_path = os.path.join(os.path.dirname(config_path), "base.yaml")
    base = OmegaConf.load(base_path) if os.path.isfile(base_path) else OmegaConf.create()
    return OmegaConf.merge(base, OmegaConf.load(config_path))
