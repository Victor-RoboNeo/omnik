"""Read-only dashboard readers, bounded curves, path isolation and SSE."""

import http.client
import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.parse import quote

from omnik.omni_ik.fk_policy.dashboard import APP_NAME
from omnik.omni_ik.fk_policy.dashboard.server import make_server
from omnik.omni_ik.fk_policy.dashboard.store import (
  ExperimentStore, IncrementalJSONL, MAX_METADATA_BYTES, downsample, normalize_metric,
)


class StoreTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.root = Path(self.temporary.name)

  def tearDown(self):
    self.temporary.cleanup()

  def run_dir(self, name="run-a", rows=None):
    path = self.root / name
    path.mkdir()
    if rows is not None:
      (path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path

  def test_incremental_partial_tail_and_bad_json(self):
    path = self.root / "metrics.jsonl"
    path.write_bytes(b'{"steps":1}\n{"steps":')
    reader = IncrementalJSONL()
    reader.update(path)
    self.assertEqual(reader.metrics_count, 1)
    self.assertEqual(reader.pending, b'{"steps":')
    with path.open("ab") as stream:
      stream.write(b'2}\n{broken}\n{"steps":3}\n')
    reader.update(path)
    self.assertEqual([row["steps"] for row in reader.rows], [1, 2, 3])
    self.assertEqual(reader.parse_errors, 1)
    reader.update(path)
    self.assertEqual(reader.metrics_count, 3)
    self.assertFalse(reader.pending)

  def test_truncate_replace_and_same_size_rewrite(self):
    path = self.root / "metrics.jsonl"
    path.write_text('{"steps":111}\n{"steps":222}\n')
    reader = IncrementalJSONL()
    reader.update(path)
    path.write_text('{"steps":3}\n')
    reader.update(path)
    self.assertEqual(list(reader.rows), [{"steps": 3}])
    replacement = self.root / "new.jsonl"
    replacement.write_text('{"steps":4}\n')
    replacement.replace(path)
    reader.update(path)
    self.assertEqual(list(reader.rows), [{"steps": 4}])
    path.write_text('{"steps":5}\n')
    reader.update(path)
    self.assertEqual(list(reader.rows), [{"steps": 5}])
    self.assertEqual(reader.reset_count, 3)

  def test_retention_and_nonfinite_rows(self):
    path = self.root / "metrics.jsonl"
    path.write_text("".join(json.dumps({"steps": i}) + "\n" for i in range(6))
      + '{"steps":NaN}\n{"steps":1e9999}\n[]\n')
    reader = IncrementalJSONL(max_rows=3)
    reader.update(path)
    self.assertEqual(reader.metrics_count, 6)
    self.assertEqual([row["steps"] for row in reader.rows], [3, 4, 5])
    self.assertEqual(reader.parse_errors, 3)

  def test_config_alias_control_steps_and_secret_redaction(self):
    path = self.run_dir(rows=[{"steps": 16384, "mean_reward": .2,
      "mean_max_hand_orientation_error_rad": math.pi,
      "mean_reward_position_tier1": .01, "mean_reward_position_tier2": .02,
      "mean_reward_position_tier3": 0}])
    (path / "resolved_config.json").write_text(json.dumps({
      "config": {"num_envs": 2048, "replay_capacity": 1280000, "flashsac": {},
        "password": "do-not-expose", "nested": {"api_token": "also-secret"}},
      "distributed": {"world_size": 4}}))
    store = ExperimentStore(self.root)
    detailed = store.get_run("run-a")["run"]
    self.assertEqual(detailed["latest"]["control_steps"], 2)
    self.assertAlmostEqual(detailed["latest"]["mean_reward_position"], .03)
    self.assertEqual(detailed["latest"]["mean_max_hand_orientation_error_deg"], 180)
    self.assertEqual(detailed["config"]["num_envs_per_rank"], 2048)
    self.assertEqual(detailed["config"]["temperature_mode"], "adaptive")
    self.assertEqual(detailed["config"]["flashsac"]["initial_temperature"], .01)
    self.assertNotIn("do-not-expose", json.dumps(detailed))
    self.assertNotIn("also-secret", json.dumps(detailed))
    self.assertIn("control_steps", detailed["available_metrics"])
    legacy = normalize_metric({"step": 8192, "alpha": .1, "global_num_envs": 8192}, {})
    self.assertEqual(legacy["control_steps"], 1)
    self.assertEqual(legacy["temperature"], .1)

  def test_discovery_rejects_traversal_and_external_symlinks(self):
    self.run_dir(rows=[{"steps": 1}])
    outside = self.root / "outside"
    outside.mkdir()
    (outside / "metrics.jsonl").write_text('{"steps":999}\n')
    (self.root / "symlink-run").symlink_to(outside, target_is_directory=True)
    inside = self.run_dir("linked-file")
    (inside / "job_state.json").write_text('{}')
    (inside / "metrics.jsonl").symlink_to(outside / "metrics.jsonl")
    store = ExperimentStore(self.root)
    self.assertNotIn("symlink-run", [run["id"] for run in store.snapshot()["runs"]])
    self.assertEqual(store.get_run("linked-file")["run"]["metrics_count"], 0)
    for value in ("..", "../run-a", "run-a/..", "run-a\\secret", "/etc/passwd"):
      with self.assertRaises(ValueError):
        store.get_run(value)
    with self.assertRaises(KeyError):
      store.get_run("does-not-exist")

  def test_small_metadata_limit_and_stale_heartbeat(self):
    path = self.run_dir(rows=[])
    (path / "resolved_config.json").write_bytes(b" " * (MAX_METADATA_BYTES + 1))
    (path / "job_state.json").write_text(json.dumps({"stage": "training", "heartbeat_unix_s": time.time() - 120}))
    run = ExperimentStore(self.root).get_run("run-a")["run"]
    self.assertTrue(run["stale"])
    self.assertEqual(run["status"], "stale")
    self.assertGreater(run["heartbeat_age_s"], 119)
    self.assertTrue(any("2 MiB" in error for error in run["errors"]))

  def test_downsample_keeps_sparse_events_global_extrema_and_endpoints(self):
    rows = [{"steps": i, "mean_reward_complete_path_bonus": 0,
      "mean_max_hand_position_error_m": .1, "mean_max_hand_orientation_error_rad": .2}
      for i in range(5000)]
    rows[1234]["mean_reward_complete_path_bonus"] = 50
    rows[2718]["mean_max_hand_position_error_m"] = 20
    rows[3141]["mean_max_hand_orientation_error_rad"] = math.pi
    sampled = downsample(rows, 1000)
    indices = [row["steps"] for row in sampled]
    self.assertEqual(len(sampled), 1000)
    self.assertEqual(indices, sorted(set(indices)))
    self.assertTrue({0, 1234, 2718, 3141, 4999}.issubset(indices))
    self.assertEqual(downsample(rows, 1), [rows[-1]])


class HTTPTests(unittest.TestCase):
  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.root = Path(self.temporary.name) / "runs"
    self.root.mkdir()
    run = self.root / "experiment-a"
    run.mkdir()
    (run / "resolved_config.json").write_text(json.dumps({
      "config": {"num_envs": 2048}, "distributed": {"world_size": 4}}))
    (run / "metrics.jsonl").write_text('{"steps":8192,"mean_reward":1}\n{"steps":16384,"mean_reward":2}\n')
    self.static = Path(self.temporary.name) / "static"
    self.static.mkdir()
    (self.static / "index.html").write_text("<html>Dashboard</html>")
    (self.static / "app.js").write_text("console.log('dashboard')")
    self.server = make_server(self.root, port=0, refresh_seconds=.02, static_root=self.static)
    self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    self.thread.start()

  def tearDown(self):
    self.server.shutdown()
    self.server.server_close()
    self.thread.join(2)
    self.temporary.cleanup()

  def request(self, path, method="GET"):
    connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
    connection.request(method, path)
    response = connection.getresponse()
    content = response.read()
    status, headers = response.status, dict(response.getheaders())
    connection.close()
    return status, headers, content

  def test_health_overview_detail_and_static(self):
    status, headers, content = self.request("/healthz")
    health = json.loads(content)
    self.assertEqual(status, 200)
    self.assertEqual(headers["Cache-Control"], "no-store")
    self.assertEqual(health["app"], APP_NAME)
    self.assertEqual(health["root"], str(self.root.resolve()))
    self.assertEqual(health["port"], self.server.server_port)
    self.assertGreater(health["pid"], 0)
    runs = json.loads(self.request("/api/experiments")[2])["runs"]
    self.assertEqual(runs[0]["id"], "experiment-a")
    self.assertNotIn("series", runs[0])
    detail = json.loads(self.request("/api/run?id=experiment-a&max_points=1")[2])["run"]
    self.assertEqual(len(detail["series"]), 1)
    self.assertEqual(detail["series"][0]["control_steps"], 2)
    self.assertEqual(self.request("/")[0], 200)
    self.assertEqual(self.request("/static/app.js")[0], 200)

  def test_http_traversal_validation_and_read_only(self):
    for path, expected in (("/api/run?id=" + quote("../experiment-a"), 400),
        ("/api/run?id=missing", 404), ("/api/run?id=experiment-a&max_points=0", 400),
        ("/api/events?runs=a,b,c,d,e", 400), ("/static/%2e%2e/index.html", 400)):
      status, headers, _ = self.request(path)
      self.assertEqual(status, expected, path)
      self.assertEqual(headers["Cache-Control"], "no-store")
    self.assertEqual(self.request("/api/experiments", "POST")[0], 405)

  def test_sse_selected_and_overview_snapshots_with_heartbeat(self):
    for suffix, detailed in (("?runs=experiment-a&max_points=1", True), ("", False)):
      connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
      connection.request("GET", "/api/events" + suffix)
      response = connection.getresponse()
      self.assertEqual(response.status, 200)
      self.assertIn("text/event-stream", response.getheader("Content-Type"))
      lines = []
      while len(lines) < 12:
        line = response.readline().decode().strip()
        lines.append(line)
        if line.startswith(": heartbeat"):
          break
      self.assertIn("retry: 2000", lines)
      self.assertIn("event: snapshot", lines)
      payload = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
      self.assertEqual(payload["runs"][0]["id"], "experiment-a")
      self.assertEqual("series" in payload["runs"][0], detailed)
      self.assertTrue(any(line.startswith(": heartbeat") for line in lines))
      response.close()
      connection.close()

  def test_sse_unchanged_refresh_only_sends_heartbeat_and_append_pushes_snapshot(self):
    connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
    connection.request("GET", "/api/events?runs=experiment-a")
    response = connection.getresponse()
    self.assertEqual(response.status, 200)

    def message():
      lines = []
      while True:
        line = response.readline().decode().strip()
        if not line:
          return lines
        lines.append(line)

    try:
      self.assertEqual(message(), ["retry: 2000"])
      first = message()
      self.assertEqual(first[0], "event: snapshot")
      first_payload = json.loads(first[1].removeprefix("data: "))
      self.assertEqual(first_payload["runs"][0]["latest"]["control_steps"], 2)
      self.assertTrue(message()[0].startswith(": heartbeat"))
      # Wait for a complete unchanged refresh: no duplicate metric payload.
      self.assertTrue(message()[0].startswith(": heartbeat"))
      with (self.root / "experiment-a" / "metrics.jsonl").open("a") as stream:
        stream.write('{"steps":24576,"mean_reward":3}\n')
      for _ in range(20):
        update = message()
        if update[0] == "event: snapshot":
          payload = json.loads(update[1].removeprefix("data: "))
          self.assertEqual(payload["runs"][0]["metrics_count"], 3)
          self.assertEqual(payload["runs"][0]["latest"]["control_steps"], 3)
          self.assertEqual(payload["runs"][0]["series"][-1]["mean_reward"], 3)
          break
        self.assertTrue(update[0].startswith(": heartbeat"))
      else:
        self.fail("An appended metric did not trigger a snapshot")
    finally:
      response.close()
      connection.close()


if __name__ == "__main__":
  unittest.main()
