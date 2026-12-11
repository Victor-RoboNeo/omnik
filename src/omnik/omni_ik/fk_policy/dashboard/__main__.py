"""Serve local FK policy curves without changing any experiment files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import APP_NAME
from .server import make_server


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", default="datasets/data/fk_policy", help="Parent directory containing experiment runs")
  parser.add_argument("--host", default="127.0.0.1", help="Bind address; use SSH forwarding for remote access")
  parser.add_argument("--port", type=int, default=18766)
  parser.add_argument("--refresh-seconds", type=float, default=2.0)
  args = parser.parse_args(argv)
  root = Path(args.root).expanduser().resolve()
  if not root.is_dir():
    parser.error(f"Experiment root is not a directory: {root}")
  if not 0 <= args.port <= 65535:
    parser.error("port must be between 0 and 65535")
  try:
    server = make_server(root, host=args.host, port=args.port, refresh_seconds=args.refresh_seconds)
  except ValueError as exc:
    parser.error(str(exc))
  print(json.dumps(dict(app=APP_NAME, root=str(root), host=args.host,
    port=server.server_port, refresh_seconds=args.refresh_seconds)), flush=True)
  try:
    server.serve_forever(poll_interval=.5)
  except KeyboardInterrupt:
    pass
  finally:
    server.server_close()


if __name__ == "__main__":
  main()
