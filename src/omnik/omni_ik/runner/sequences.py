"""Contiguous replay windows for the original SuperMimic learners."""

from __future__ import annotations

import numpy as np


def transition_windows(data, rows, length):
  """Return row indices for ``length`` consecutive transitions per window.

  A source trajectory's different IK solutions are separate replay episodes.
  Sorting or concatenating transition files cannot create edges between them.
  No terminal padding is used: callers choose a horizon the clip contains.
  """
  if isinstance(length, bool) or int(length) != length or length < 1:
    raise ValueError("Window length must be a positive integer")
  length = int(length)
  rows = np.asarray(rows, dtype=np.int64)
  if not len(rows):
    return np.empty((0, length), dtype=np.int64)
  candidates = np.asarray(
    data.get("candidate_id", np.zeros(len(data["state"]), dtype=int))
  )
  sources = np.asarray(data["clip_id"])
  indices = np.asarray(data["transition_index"])
  episodes = {}
  for row in rows:
    key = (str(sources[row]), int(candidates[row]))
    episodes.setdefault(key, []).append(int(row))
  windows = []
  for episode in episodes.values():
    episode.sort(key=lambda row: int(indices[row]))
    run = []
    for row in episode:
      if run:
        previous = run[-1]
        gap = int(indices[row]) - int(indices[previous])
        if gap == 0:
          raise ValueError("Duplicate source/candidate/transition index")
        if gap != 1:
          run = []
        elif not np.allclose(
          data["next_state"][previous], data["state"][row], rtol=1e-5, atol=1e-6
        ):
          raise ValueError(
            "Adjacent replay transitions must share the same boundary state"
          )
      run.append(row)
      if len(run) >= length:
        windows.append(run[-length:])
  if not windows:
    raise ValueError(f"No trajectory contains {length} consecutive transitions")
  return np.asarray(windows, dtype=np.int64)
