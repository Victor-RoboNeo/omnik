#!/usr/bin/env python3
"""Start, inspect, or stop the standalone FK training dashboard.

Examples (use the Python interpreter containing the installed omnik package)::

  python script/fk_dashboard.py start
  python script/fk_dashboard.py status
  python script/fk_dashboard.py stop
  python script/fk_dashboard.py serve --port 18766

The backend CLI is ``python -m omnik.omni_ik.fk_policy.dashboard --root ROOT
--host HOST --port PORT``. Its HTTP 200 /healthz response must include
``app='omnik-fk-dashboard', pid=os.getpid(), root=<resolved root>, port=<port>``.
No training process, training setting, or shell startup file is changed.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


APP = "omnik-fk-dashboard"
MODULE = "omnik.omni_ik.fk_policy.dashboard"
DEFAULT_PORT = 18766
START_TIMEOUT_SECONDS = 10.0


class DashboardError(RuntimeError):
  """Actionable service-management failure, rendered as JSON by the CLI."""


def _port(value):
  try:
    port = int(value)
  except (TypeError, ValueError):
    raise argparse.ArgumentTypeError("port must be an integer") from None
  if not 1 <= port <= 65535:
    raise argparse.ArgumentTypeError("port must be between 1 and 65535")
  return port


def parser():
  result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  actions = result.add_subparsers(dest="action", required=True)
  default_repo = Path(__file__).resolve().parents[1]
  for action in ("start", "status", "stop", "serve"):
    command = actions.add_parser(action, help={
      "start": "Start a detached service, or reuse its matching healthy instance",
      "status": "Report the service health and ownership as JSON",
      "stop": "Stop only a process owned and identified by this launcher",
      "serve": "Run the dashboard in the foreground using this interpreter",
    }[action])
    command.add_argument("--repo", type=Path, default=default_repo,
                         help="Repository directory (default: script's parent repository)")
    command.add_argument("--root", type=Path,
                         help="Experiment root (default: REPO/../datasets/data/fk_policy)")
    command.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    command.add_argument("--port", type=_port, default=DEFAULT_PORT)
    command.add_argument("--state-dir", type=Path,
                         help="PID/state/log directory (default: REPO/../.fk_policy_dashboard)")
  return result


def _configuration(args):
  repo = args.repo.expanduser().resolve()
  root = (args.root or repo.parent / "datasets" / "data" / "fk_policy").expanduser().resolve()
  state_dir = (args.state_dir or repo.parent / ".fk_policy_dashboard").expanduser().resolve()
  if not args.host.strip() or any(character.isspace() for character in args.host):
    raise DashboardError("host must be a nonempty address without whitespace")
  return dict(repo=repo, root=root, state_dir=state_dir, host=args.host, port=args.port)


def _connect_host(host):
  # Wildcard listeners are queried locally, never through an external interface.
  return {"0.0.0.0": "127.0.0.1", "::": "::1", "[::]": "::1"}.get(host, host.strip("[]"))


def _url(config):
  host = _connect_host(config["host"])
  authority = f"[{host}]" if ":" in host else host
  return f"http://{authority}:{config['port']}"


def _paths(config):
  state_dir = config["state_dir"]
  return (state_dir / f"server-{config['port']}.json",
          state_dir / f"server-{config['port']}.lock", state_dir / "server.log")


@contextmanager
def _locked(config):
  config["state_dir"].mkdir(parents=True, exist_ok=True)
  _, lock_path, _ = _paths(config)
  with lock_path.open("a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    try:
      yield
    finally:
      fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read_state(config):
  path, _, _ = _paths(config)
  try:
    state = json.loads(path.read_text(encoding="utf-8"))
  except FileNotFoundError:
    return None
  except (OSError, ValueError) as error:
    raise DashboardError(f"Cannot read service state {path}: {error}") from error
  if not isinstance(state, dict) or state.get("app") != APP:
    raise DashboardError(f"Unrecognized service state at {path}; no process was changed")
  return state


def _write_state(config, state):
  path, _, _ = _paths(config)
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as handle:
      temporary = Path(handle.name)
      json.dump(state, handle, ensure_ascii=False, indent=2)
      handle.write("\n")
      handle.flush()
      os.fsync(handle.fileno())
    os.replace(temporary, path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def _health(config, timeout=.6):
  request = Request(_url(config) + "/healthz", headers={"Accept": "application/json"})
  try:
    # Avoid inherited HTTP proxies when querying a local service.
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
      if response.status != 200:
        return None
      data = json.loads(response.read(65537))
  except (OSError, ValueError, HTTPError, URLError):
    return None
  return data if isinstance(data, dict) else None


def _matching_health(config, health, *, pid=None):
  if not health or health.get("app") != APP:
    return False
  if isinstance(health.get("pid"), bool) or not isinstance(health.get("pid"), int) or health["pid"] <= 0:
    return False
  if not isinstance(health.get("root"), str) or health.get("port") != config["port"]:
    return False
  if Path(health["root"]).expanduser().resolve() != config["root"]:
    return False
  return pid is None or health["pid"] == pid


def _process_identity(pid):
  """Read command and birth identity, rejecting zombies and PID reuse.

  Linux uses the kernel start-time tick, not an imprecise wall-clock timestamp.
  The ps fallback supports local macOS launcher checks without adding packages.
  """
  if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
    return None
  proc_dir = Path("/proc") / str(pid)
  if Path("/proc").is_dir():
    try:
      stat = (proc_dir / "stat").read_text()
      # A process name may itself contain spaces or parentheses.
      fields = stat[stat.rfind(")") + 2:].split()
      if fields[0] == "Z":
        return None
      command = [part.decode(errors="surrogateescape") for part in (proc_dir / "cmdline").read_bytes().split(b"\0") if part]
      birth = "linux:" + fields[19]  # /proc/<pid>/stat field 22.
    except (OSError, IndexError):
      return None
    return dict(pid=pid, command=command, birth=birth)
  try:
    command_result = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "command="],
                                    capture_output=True, text=True, timeout=1, check=False)
    birth_result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                                  capture_output=True, text=True, timeout=1, check=False)
    status_result = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                                   capture_output=True, text=True, timeout=1, check=False)
    if (command_result.returncode or birth_result.returncode or not command_result.stdout.strip()
        or status_result.stdout.lstrip().startswith("Z")):
      return None
    return dict(pid=pid, command=shlex.split(command_result.stdout.strip()),
                birth="ps:" + birth_result.stdout.strip())
  except (OSError, ValueError, subprocess.TimeoutExpired):
    return None


def _same_command(actual, expected):
  if actual == expected:
    return True
  # Apple's framework Python changes argv[0] to its Python.app executable during
  # initialization. Its PID/birth and every module/CLI argument remain exact.
  return (sys.platform == "darwin" and bool(actual) and bool(expected)
          and actual[1:] == expected[1:]
          and Path(actual[0]).name.lower().startswith("python")
          and Path(expected[0]).name.lower().startswith("python"))


def _owned_identity(state):
  if not state or state.get("app") != APP or not isinstance(state.get("command"), list):
    return False
  current = _process_identity(state.get("pid"))
  return bool(current and current["birth"] == state.get("birth")
              and _same_command(current["command"], state["command"])
              and len(current["command"]) >= 3
              and current["command"][1:3] == ["-m", MODULE])


def _port_in_use(config):
  try:
    with socket.create_connection((_connect_host(config["host"]), config["port"]), timeout=.5):
      return True
  except OSError:
    return False


def _command_environment(config):
  command = [sys.executable, "-m", MODULE, "--root", str(config["root"]),
             "--host", config["host"], "--port", str(config["port"])]
  environment = os.environ.copy()
  source = str(config["repo"] / "src")
  environment["PYTHONPATH"] = source + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
  return command, environment


def _result(config, *, running=False, pid=None, **extra):
  result = dict(running=bool(running), pid=pid, url=_url(config),
                root=str(config["root"]), port=config["port"], app=APP)
  result.update(extra)
  return result


def status(config):
  state = _read_state(config)
  health = _health(config)
  matching = _matching_health(config, health)
  owned = _owned_identity(state)
  pid = health["pid"] if matching else (state.get("pid") if owned else None)
  result = _result(config, running=matching, pid=pid, managed=bool(owned and matching and state["pid"] == pid),
                   process_alive=owned)
  if health and not matching:
    result["error"] = "Port serves a different application or a different experiment root/configuration"
  elif owned and not matching:
    result["error"] = "Owned dashboard process exists but its health endpoint is unavailable"
  return result


def _wait_for_health(config, pid, process=None):
  deadline = time.monotonic() + START_TIMEOUT_SECONDS
  while time.monotonic() < deadline:
    remaining = deadline - time.monotonic()
    health = _health(config, timeout=min(.5, max(.01, remaining)))
    if _matching_health(config, health, pid=pid):
      return True
    if process is not None and process.poll() is not None:
      return False
    time.sleep(min(.1, max(0, deadline - time.monotonic())))
  return False


def _terminate_owned(state):
  """Signal only the exact recorded process; never signal a process group."""
  if not _owned_identity(state):
    raise DashboardError("Saved PID does not match the recorded dashboard command/birth; refusing to signal it")
  pid = state["pid"]
  try:
    os.kill(pid, signal.SIGTERM)
  except ProcessLookupError:
    return
  deadline = time.monotonic() + 5
  while time.monotonic() < deadline:
    if _process_identity(pid) is None:
      return
    time.sleep(.1)
  # Check identity again before escalation: the PID may already have been reused.
  if not _owned_identity(state):
    raise DashboardError("Process identity changed while stopping; no further signal was sent")
  try:
    os.kill(pid, signal.SIGKILL)
  except ProcessLookupError:
    return
  deadline = time.monotonic() + 2
  while time.monotonic() < deadline:
    if _process_identity(pid) is None:
      return
    time.sleep(.1)
  raise DashboardError(f"Owned dashboard PID {pid} did not stop")


def start(config):
  with _locked(config):
    state = _read_state(config)
    health = _health(config)
    if _matching_health(config, health):
      return _result(config, running=True, pid=health["pid"], reused=True,
                     managed=bool(_owned_identity(state) and state["pid"] == health["pid"]))
    if health is not None or _port_in_use(config):
      raise DashboardError(f"Port {config['port']} is occupied by a different or unhealthy service; no process was changed")
    if _owned_identity(state):
      if _wait_for_health(config, state["pid"]):
        return _result(config, running=True, pid=state["pid"], reused=True, managed=True)
      raise DashboardError("The owned dashboard is still running but unhealthy; inspect server.log or stop it explicitly")
    if not (config["repo"] / "src").is_dir():
      raise DashboardError(f"Repository source directory does not exist: {config['repo'] / 'src'}")
    command, environment = _command_environment(config)
    _, _, log_path = _paths(config)
    with log_path.open("ab", buffering=0) as log:
      process = subprocess.Popen(command, cwd=config["repo"], env=environment,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    identity = _process_identity(process.pid)
    if identity is None or not _same_command(identity["command"], command):
      process.poll()
      raise DashboardError(f"Dashboard exited before its process identity could be recorded; inspect {log_path}")
    state = dict(app=APP, pid=process.pid, command=command, birth=identity["birth"],
                 started_at=datetime.now(timezone.utc).isoformat(), root=str(config["root"]),
                 repo=str(config["repo"]), host=config["host"], port=config["port"],
                 interpreter=sys.executable)
    try:
      _write_state(config, state)
      if not _wait_for_health(config, process.pid, process):
        raise DashboardError(f"Dashboard did not become healthy within 10 seconds; inspect {log_path}")
    except BaseException:
      # Only this launcher's newly started child is eligible for cleanup.
      if _owned_identity(state):
        _terminate_owned(state)
      process.poll()
      state_path, _, _ = _paths(config)
      state_path.unlink(missing_ok=True)
      raise
    return _result(config, running=True, pid=process.pid, reused=False, managed=True,
                   log=str(log_path))


def stop(config):
  with _locked(config):
    state = _read_state(config)
    health = _health(config)
    if state is None:
      if health is not None or _port_in_use(config):
        raise DashboardError("No owned service state exists; refusing to stop the process on this port")
      return _result(config, stopped=False)
    if _process_identity(state.get("pid")) is not None:
      _terminate_owned(state)
    elif health is not None or _port_in_use(config):
      raise DashboardError("Recorded service is gone and the port belongs to another process; no signal was sent")
    path, _, _ = _paths(config)
    path.unlink(missing_ok=True)
    return _result(config, stopped=True, previous_pid=state.get("pid"))


def serve(config):
  if not (config["repo"] / "src").is_dir():
    raise DashboardError(f"Repository source directory does not exist: {config['repo'] / 'src'}")
  command, environment = _command_environment(config)
  os.chdir(config["repo"])
  os.execvpe(command[0], command, environment)


def main(argv=None):
  args = parser().parse_args(argv)
  config = None
  try:
    config = _configuration(args)
    result = {"start": start, "status": status, "stop": stop, "serve": serve}[args.action](config)
    if result is not None:
      print(json.dumps(result, ensure_ascii=False))
    return 0
  except (DashboardError, OSError) as error:
    result = (_result(config, error=str(error)) if config is not None
              else dict(running=False, pid=None, app=APP, error=str(error)))
    print(json.dumps(result, ensure_ascii=False))
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
