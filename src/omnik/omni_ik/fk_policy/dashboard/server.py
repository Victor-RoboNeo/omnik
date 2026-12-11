"""Read-only HTTP and server-sent events for experiment monitoring."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

from . import APP_NAME
from .store import ExperimentStore, MAX_POINTS


class DashboardHTTPServer(ThreadingHTTPServer):
  daemon_threads = True
  allow_reuse_address = True

  def __init__(self, address, store, *, static_root=None):
    self.store = store
    self.static_root = Path(static_root or Path(__file__).with_name("static")).resolve()
    self.stop_event = threading.Event()
    super().__init__(address, DashboardHandler)

  def shutdown(self):
    self.stop_event.set()
    super().shutdown()

  def server_close(self):
    self.stop_event.set()
    super().server_close()


class DashboardHandler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def end_headers(self):
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    super().end_headers()

  def _bytes(self, content, content_type="application/json; charset=utf-8", status=200):
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(content)))
    self.end_headers()
    if self.command != "HEAD":
      try:
        self.wfile.write(content)
      except (BrokenPipeError, ConnectionResetError, TimeoutError):
        pass

  def _json(self, value, status=200):
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    self._bytes(content, status=status)

  @staticmethod
  def _max_points(query):
    raw = query.get("max_points", [str(MAX_POINTS)])
    if len(raw) != 1:
      raise ValueError("max_points must appear once")
    try:
      points = int(raw[0])
    except ValueError as exc:
      raise ValueError("max_points must be a positive integer") from exc
    if points < 1:
      raise ValueError("max_points must be a positive integer")
    return min(points, MAX_POINTS)

  def do_HEAD(self):
    self.do_GET()

  def do_GET(self):
    try:
      parts = urlsplit(self.path)
      path = unquote(parts.path)
      query = parse_qs(parts.query, keep_blank_values=True, max_num_fields=20)
      if path == "/healthz":
        self._json(dict(app=APP_NAME, status="ok", root=str(self.server.store.root),
          server_time=time.time(), pid=os.getpid(), port=self.server.server_port))
      elif path == "/api/experiments":
        self._json(self.server.store.snapshot())
      elif path == "/api/run":
        ids = query.get("id", [])
        if len(ids) != 1:
          raise ValueError("Provide one experiment id")
        self._json(self.server.store.get_run(ids[0], self._max_points(query)))
      elif path == "/api/events":
        if self.command == "HEAD":
          self._json({"error": "SSE requires GET"}, 405)
          return
        self._events(query)
      else:
        self._static(path)
    except KeyError:
      self._json({"error": "Experiment not found"}, 404)
    except (ValueError, UnicodeError) as exc:
      self._json({"error": str(exc)}, 400)
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
      return
    except OSError:
      self._json({"error": "Experiment files are temporarily unavailable"}, 503)

  def _events(self, query):
    selected = query.get("runs", [""])
    if len(selected) != 1:
      raise ValueError("runs must appear once")
    run_ids = list(dict.fromkeys(item for item in selected[0].split(",") if item)) or None
    points = self._max_points(query)
    # Validate IDs and file availability before switching to streaming headers.
    snapshot = self.server.store.snapshot(run_ids, points)
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
    self.send_header("Connection", "keep-alive")
    self.send_header("X-Accel-Buffering", "no")
    self.end_headers()
    self.connection.settimeout(10)
    try:
      self.wfile.write(b"retry: 2000\n\n")
      previous_signature = None
      while not self.server.stop_event.is_set():
        signature = (snapshot.get("error"), tuple((
          run["id"], run["metrics_count"], run["updated_unix_s"], run["status"], run["stale"],
          len(run["checkpoints"]), run["parse_errors"], run["log_reset_count"])
          for run in snapshot["runs"]))
        if signature != previous_signature:
          payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
          self.wfile.write(f"event: snapshot\ndata: {payload}\n\n".encode("utf-8"))
          previous_signature = signature
        self.wfile.write(f": heartbeat {time.time():.3f}\n\n".encode("utf-8"))
        self.wfile.flush()
        if self.server.stop_event.wait(self.server.store.refresh_seconds):
          break
        try:
          snapshot = self.server.store.snapshot(run_ids, points)
        except KeyError:
          # Deleted runs disappear cleanly; reconnect can refresh the selection.
          snapshot = {"server_time": time.time(), "root": str(self.server.store.root), "runs": [],
            "error": "A selected experiment is no longer available"}
    except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
      return
    finally:
      self.close_connection = True

  def _static(self, path):
    if path == "/":
      relative = Path("index.html")
    elif path.startswith("/static/"):
      relative = Path(path.removeprefix("/static/"))
    else:
      self._json({"error": "Not found"}, 404)
      return
    if (relative.is_absolute() or ".." in relative.parts or "\\" in str(relative)
        or "\x00" in str(relative)):
      raise ValueError("Invalid static path")
    candidate = (self.server.static_root / relative).resolve()
    if not candidate.is_relative_to(self.server.static_root) or not candidate.is_file():
      self._json({"error": "Not found"}, 404)
      return
    if candidate.stat().st_size > 4 * 1024 * 1024:
      self._json({"error": "Static asset is too large"}, 413)
      return
    content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
    if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
      content_type += "; charset=utf-8"
    self._bytes(candidate.read_bytes(), content_type)

  def _readonly(self):
    self._json({"error": "This dashboard is read-only"}, 405)

  do_POST = do_PUT = do_PATCH = do_DELETE = _readonly


def make_server(root, *, host="127.0.0.1", port=18766, refresh_seconds=2.0, static_root=None):
  return DashboardHTTPServer((host, port), ExperimentStore(root, refresh_seconds), static_root=static_root)
