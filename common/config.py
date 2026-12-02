"""Yaml config loading."""
import os
import sys

from omegaconf import OmegaConf


def load_config(default_path):
    """Loads default_path (or `--config <path>` if given) merged over the base.yaml next to it."""
    config_path = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else default_path
    base_path = os.path.join(os.path.dirname(config_path), "base.yaml")
    base = OmegaConf.load(base_path) if os.path.isfile(base_path) else OmegaConf.create()
    return OmegaConf.merge(base, OmegaConf.load(config_path))
