"""Shared 30 Hz link between the Pico preview and live inference."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

CONTROL_HZ = 30
CONTROL_DT = 1.0 / CONTROL_HZ
PICO_HZ = CONTROL_HZ
PICO_DT = CONTROL_DT
PREVIEW_FRAMES = 5
STATE_MAX_AGE_S = 2.0 * CONTROL_DT
DIR = Path(tempfile.gettempdir()) / "omnik-control"
PREVIEW_PATH = DIR / "umi_preview.json"
CONNECT_HOME_REQUEST = DIR / "connect_home_request.json"
CONNECT_HOME_STATUS = DIR / "connect_home_status.json"
CONTROL_HOME_STATUS = DIR / "control_home_status.json"


def write_json(path: Path, payload: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(payload))
  temporary.replace(path)


def read_json(path: Path) -> dict | None:
  try:
    payload = json.loads(path.read_text())
  except (OSError, json.JSONDecodeError):
    return None
  if not isinstance(payload, dict):
    return None
  return payload
