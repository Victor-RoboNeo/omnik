"""Open the XRoboToolkit service and a live Pico controller terminal."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

from .terminal import XR_ENV, open_terminal, pids, xr_python

SERVICE_DIR = Path("/opt/apps/roboticsservice")


def open_teleop(config: Path) -> None:
  del config
  _open_service_terminal()
  _open_monitor_terminal()


def _open_service_terminal() -> None:
  if pids("RoboticsServiceProcess"):
    print("runXRService is already running")
    return
  open_terminal("runXRService", _service_command())
  print(f"opened runXRService ({SERVICE_DIR})")


def _open_monitor_terminal() -> None:
  if pids("omnik.control.pico"):
    print("Pico controller monitor is already running")
    return
  src = Path(__file__).resolve().parents[2]
  command = "\n".join(
    [
      f"export PYTHONPATH={shlex.quote(str(src))}",
      f"{shlex.quote(str(xr_python()))} -m omnik.control.pico",
    ]
  )
  open_terminal("Pico controllers", command)
  print(f"opened Pico controller monitor (conda {XR_ENV})")


def _service_command() -> str:
  for name in ("runXRService", "runXRService.sh"):
    path = SERVICE_DIR / name
    if path.is_file() and os.access(path, os.X_OK):
      return shlex.quote(str(path))
  process = SERVICE_DIR / "RoboticsServiceProcess"
  if not process.is_file():
    raise RuntimeError(
      "XRoboToolkit PC service was not found at "
      f"{SERVICE_DIR}/runService.sh. Install XRoboToolkit-PC-Service first."
    )
  directory = shlex.quote(str(SERVICE_DIR))
  # runService.sh starts RoboticsServiceProcess in the background and exits.
  # Run it in the foreground so this terminal keeps the service and its log.
  # Service libraries stay ahead of the conda prefix.
  return "\n".join(
    [
      f"DIR={directory}",
      'export LD_LIBRARY_PATH="$DIR:$DIR/lib:$DIR/SDK/x64:$LD_LIBRARY_PATH"',
      'export QT_PLUGIN_PATH="$DIR/plugins/:$QT_PLUGIN_PATH"',
      'export QT_QML_PATH="$DIR/qml/:$QT_QML_PATH"',
      'cd "$DIR"',
      "./RoboticsServiceProcess",
    ]
  )

