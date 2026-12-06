"""Small, atomic, non-pickle data files."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np


def read_npz(path):
  with np.load(path, allow_pickle=False) as archive:
    return {key: archive[key].copy() for key in archive.files}


def metadata(data):
  return json.loads(str(np.asarray(data.get("metadata_json", "{}")).item()))


def save_npz(path, data, *, force=False):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() and not force:
    raise FileExistsError(path)
  fd, name = tempfile.mkstemp(dir=path.parent, suffix=".npz")
  try:
    with os.fdopen(fd, "wb") as stream:
      np.savez_compressed(stream, **data)
    if force:
      os.replace(name, path)
    else:
      os.link(name, path)
      os.unlink(name)
  finally:
    if os.path.exists(name):
      os.unlink(name)


def json_array(value):
  return np.asarray(json.dumps(value, allow_nan=False, sort_keys=True))
