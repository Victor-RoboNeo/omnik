"""Exercise real spawn processes and the shared episode queue without CUDA."""

import time
from dataclasses import replace

from omnik.omni_ik.data.gd.build import _run_workers
from omnik.omni_ik.data.gd.config import GDConfig


def _queue_worker(robot_path, config, device, jobs, results, stop, overwrite):
  seen = []
  while not stop.is_set():
    job = jobs.get()
    if job is None:
      break
    results.put(dict(event="claimed", device=device, job_id=job["id"]))
    time.sleep(.01)
    seen.append(job["id"])
    results.put(dict(event="finished", job_id=job["id"], success=True,
                     outcome=dict(input=job["input"], output=job["output"], device=device)))
  results.put(dict(event="worker_done", device=device, statistics=dict(
    seen=seen, capacity=config.slots)))


def _crashing_worker(robot_path, config, device, jobs, results, stop, overwrite):
  if device == "cuda:0":
    job = jobs.get()
    results.put(dict(event="claimed", device=device, job_id=job["id"]))
    results.put(dict(event="worker_error", device=device, error="injected worker failure"))
    return
  _queue_worker(robot_path, config, device, jobs, results, stop, overwrite)


def _jobs(count):
  return [dict(id=i, input=f"input-{i}.npz", output=f"output-{i}.npz") for i in range(count)]


def test_spawn_shared_queue_exactly_once_and_capacity():
  events = []
  jobs = _jobs(13)
  cfg = replace(GDConfig(), devices=("cuda:0", "cuda:1"), slots=160)
  outcomes, workers, errors = _run_workers(jobs, "unused.json", cfg, overwrite=False,
                                          on_event=events.append, worker_target=_queue_worker)
  assert not errors
  assert [item["job_id"] for item in outcomes] == list(range(13))
  assert all(item["success"] for item in outcomes)
  claimed = [item["job_id"] for item in events if item["event"] == "claimed"]
  assert sorted(claimed) == list(range(13))
  assert {item["device"] for item in workers} == {"cuda:0", "cuda:1"}
  assert all(item["statistics"]["capacity"] == 7 for item in workers)


def test_worker_failure_has_terminal_outcome_for_every_episode():
  cfg = replace(GDConfig(), devices=("cuda:0", "cuda:1"), slots=2)
  outcomes, _, errors = _run_workers(_jobs(5), "unused.json", cfg, overwrite=False,
                                    worker_target=_crashing_worker)
  assert len(outcomes) == 5 and len({row["job_id"] for row in outcomes}) == 5
  assert errors and errors[0]["error"] == "injected worker failure"
  assert sum(not row["success"] for row in outcomes) == 1
  assert "WORKER_ABORTED" in next(row for row in outcomes if not row["success"])["outcome"]["error"]
