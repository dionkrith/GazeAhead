"""Yaml config loading."""
import os

from omegaconf import OmegaConf


def load_config(path):
    """Loads a dataset yaml merged over the base.yaml next to it."""
    base = OmegaConf.load(os.path.join(os.path.dirname(path), "base.yaml"))
    return OmegaConf.merge(base, OmegaConf.load(path))
