"""Interactive teleop control menu.

Run: python -m omnik.control
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .connect import launch_connect, request_home, wait_for_home
from .infer import launch_infer
from .teleop import open_teleop

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "default.json"


def _load_config(path: Path) -> dict:
  path = path.expanduser()
  if not path.is_file():
    raise FileNotFoundError(f"config not found: {path}")
  payload = json.loads(path.read_text())
  if not isinstance(payload, dict):
    raise ValueError(f"config must be a JSON object: {path}")
  return payload


def run_controller(config: Path) -> None:
  launch_infer(config)


def begin_teleop(config: Path) -> None:
  home_id = request_home()
  launch_connect(config)
  print(f"waiting for move_to_home {home_id}", flush=True)
  wait_for_home(home_id)
  print("move_to_home finished; press A on the Pico before control", flush=True)
  open_teleop(config)
  run_controller(config)


def _menu() -> str:
  return "\n".join(
    [
      "-----one-step command-----",
      f"10. begin teleop as config （default {DEFAULT_CONFIG.name}）",
      "----- step by step command -----",
      "1. connect to Robot",
      "2. open teleop",
      "3. run the controller",
      "0. exit",
      "------------------",
    ]
  )


def _read_line(prompt: str) -> str | None:
  try:
    return input(prompt).strip()
  except EOFError:
    print()
    return None


def _dispatch(choice: str, config: Path) -> bool:
  commands = {
    "1": launch_connect,
    "2": open_teleop,
    "3": launch_infer,
    "10": begin_teleop,
  }
  if choice == "0":
    return False
  command = commands.get(choice)
  if command is None:
    print(f"unknown command: {choice}")
    return True
  command(config)
  return True


def main() -> int:
  try:
    while True:
      print(_menu(), flush=True)
      choice = _read_line("Select: ")
      if choice is None:
        return 0
      config = DEFAULT_CONFIG
      if choice == "10":
        entered = _read_line(f"config （default {DEFAULT_CONFIG.name}）: ")
        if entered is None:
          return 0
        if entered:
          config = Path(entered).expanduser()
      try:
        if not _dispatch(choice, config):
          return 0
      except (OSError, ValueError, RuntimeError, ImportError, json.JSONDecodeError) as error:
        print(f"control: {error}", file=sys.stderr)
  except KeyboardInterrupt:
    print(file=sys.stderr)
    return 130


if __name__ == "__main__":
  sys.exit(main())
