"""Open a command in its own terminal under the XR-Robotics conda env."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

XR_ENV = "XR-Robotics"


def xr_python() -> Path:
  python = conda_sh().parents[2] / "envs" / XR_ENV / "bin" / "python"
  if not python.is_file():
    raise RuntimeError(f"conda env {XR_ENV} was not found at {python}")
  return python


def conda_sh() -> Path:
  home = Path.home()
  for path in (
    home / "miniconda3/etc/profile.d/conda.sh",
    home / "anaconda3/etc/profile.d/conda.sh",
    home / "miniforge3/etc/profile.d/conda.sh",
    Path("/opt/conda/etc/profile.d/conda.sh"),
  ):
    if path.is_file():
      return path
  raise RuntimeError(f"conda.sh was not found; cannot activate {XR_ENV}")


def pids(pattern: str) -> list[int]:
  result = subprocess.run(
    ["pgrep", "-f", pattern],
    check=False,
    capture_output=True,
    text=True,
  )
  found = []
  for line in result.stdout.split():
    if line.isdigit() and int(line) != os.getpid():
      found.append(int(line))
  return found


def omnik_python() -> Path:
  python = Path(__file__).resolve().parents[3] / ".venv" / "bin" / "python"
  if not python.is_file():
    raise RuntimeError(f"omnik venv python was not found at {python}")
  return python


def open_terminal(title: str, command: str, *, runtime: str = "xr") -> None:
  if runtime not in {"xr", "omnik"}:
    raise ValueError(f"unknown runtime: {runtime}")
  if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    raise RuntimeError("no graphical session; cannot open a terminal")
  script = _script(command, runtime)
  launchers = _terminal_commands(title, str(script))
  if not launchers:
    raise RuntimeError("no terminal program found (tried gnome-terminal, xterm)")
  subprocess.Popen(
    launchers[0],
    start_new_session=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    env=_child_env(runtime),
  )


def _script(command: str, runtime: str) -> Path:
  if runtime == "xr":
    python = xr_python()
    prelude = [
      "unset VIRTUAL_ENV",
      "unset PYTHONHOME",
      "unset PYTHONPATH",
      "unset _OLD_VIRTUAL_PATH",
      f"source {shlex.quote(str(conda_sh()))}",
      f"conda activate {shlex.quote(XR_ENV)}",
      f"export PATH={shlex.quote(str(python.parent))}:$PATH",
    ]
  else:
    venv = omnik_python().parent.parent
    prelude = [
      "unset PYTHONHOME",
      "unset PYTHONPATH",
      f"export VIRTUAL_ENV={shlex.quote(str(venv))}",
      'export PATH="$VIRTUAL_ENV/bin:$PATH"',
    ]
  body = "\n".join(
    [
      "#!/bin/bash",
      *prelude,
      "hash -r",
      command.rstrip(),
      "status=$?",
      "echo",
      'echo "stopped ($status)"',
      "exec bash",
      "",
    ]
  )
  directory = Path(tempfile.gettempdir()) / "omnik-control"
  directory.mkdir(parents=True, exist_ok=True)
  descriptor, name = tempfile.mkstemp(prefix="omnik-", suffix=".sh", dir=directory)
  path = Path(name)
  os.write(descriptor, body.encode())
  os.close(descriptor)
  path.chmod(0o755)
  return path


def _child_env(runtime: str) -> dict[str, str]:
  env = dict(os.environ)
  for name in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "_OLD_VIRTUAL_PATH"):
    env.pop(name, None)
  if runtime == "xr":
    python_bin = str(xr_python().parent)
    skip = ("/.venv/bin", "/omnik/.venv/")
  else:
    python_bin = str(omnik_python().parent)
    skip = ("/envs/XR-Robotics/bin",)
  parts = [python_bin]
  parts.extend(
    piece
    for piece in env.get("PATH", "").split(":")
    if piece and not any(marker in piece for marker in skip)
  )
  env["PATH"] = ":".join(parts)
  if runtime == "omnik":
    env["VIRTUAL_ENV"] = str(omnik_python().parent.parent)
  return env


def _terminal_commands(title: str, script: str) -> list[list[str]]:
  commands = []
  gnome = shutil.which("gnome-terminal")
  if gnome:
    commands.append([gnome, f"--title={title}", "--", "bash", script])
  console = shutil.which("kgx")
  if console:
    commands.append([console, "--", "bash", script])
  xfce = shutil.which("xfce4-terminal")
  if xfce:
    commands.append([xfce, f"--title={title}", "--command", f"bash {shlex.quote(script)}"])
  konsole = shutil.which("konsole")
  if konsole:
    commands.append([konsole, "--separate", f"--title={title}", "-e", "bash", script])
  generic = shutil.which("x-terminal-emulator")
  if generic and generic not in {gnome, console, xfce, konsole}:
    commands.append([generic, "-T", title, "-e", "bash", script])
  xterm = shutil.which("xterm")
  if xterm:
    commands.append([xterm, "-T", title, "-e", "bash", script])
  return commands
