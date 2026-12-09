"""Continuous dual-EEF IK with GPU batches and a shared multi-GPU job queue.

CUDA dependencies are imported only when constructing a solver worker.
"""

from .config import GDConfig, load_config


def build_gd(*args, **kwargs):
  from .build import build_gd as implementation
  return implementation(*args, **kwargs)


def build_gd_directory(*args, **kwargs):
  from .build import build_gd_directory as implementation
  return implementation(*args, **kwargs)


__all__ = ["GDConfig", "build_gd", "build_gd_directory", "load_config"]
