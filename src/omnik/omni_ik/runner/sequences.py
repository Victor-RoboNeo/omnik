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


def padded_transition_windows(data, rows, length):
  """Include real trajectory tails without inventing terminal transitions.

  Returns ``(indices, valid, clip_end)`` with shape ``[windows, length]``.
  Every selected transition can start a window. A short suffix repeats its last
  row only to provide fixed tensor shapes; its padding is never valid or an
  episode end. ``clip_end`` marks the final transition of the complete
  source/candidate in ``data``, not a gap or an arbitrary selected-row boundary.
  """
  if isinstance(length, bool) or int(length) != length or length < 1:
    raise ValueError("Window length must be a positive integer")
  length = int(length)
  rows = np.asarray(rows, dtype=np.int64)
  if not len(rows):
    shape = (0, length)
    return (np.empty(shape, dtype=np.int64), np.empty(shape, dtype=bool),
            np.empty(shape, dtype=bool))
  candidates = np.asarray(
    data.get("candidate_id", np.zeros(len(data["state"]), dtype=int))
  )
  sources = np.asarray(data["clip_id"])
  indices = np.asarray(data["transition_index"])
  final_index = {}
  for source, candidate, index in zip(sources, candidates, indices, strict=True):
    key = (str(source), int(candidate))
    final_index[key] = max(final_index.get(key, int(index)), int(index))
  episodes = {}
  for row in rows:
    key = (str(sources[row]), int(candidates[row]))
    episodes.setdefault(key, []).append(int(row))
  windows, validity, endings = [], [], []

  def append_run(run, end_index):
    run = np.asarray(run, dtype=np.int64)
    offsets = np.arange(length)[None] + np.arange(len(run))[:, None]
    valid = offsets < len(run)
    window = run[offsets.clip(max=len(run) - 1)]
    windows.append(window)
    validity.append(valid)
    endings.append(valid & (indices[window] == end_index))

  for key, episode in episodes.items():
    episode.sort(key=lambda row: int(indices[row]))
    run = []
    for row in episode:
      if run:
        previous = run[-1]
        gap = int(indices[row]) - int(indices[previous])
        if gap == 0:
          raise ValueError("Duplicate source/candidate/transition index")
        if gap != 1:
          append_run(run, final_index[key])
          run = []
        elif not np.allclose(
          data["next_state"][previous], data["state"][row], rtol=1e-5, atol=1e-6
        ):
          raise ValueError(
            "Adjacent replay transitions must share the same boundary state"
          )
      run.append(row)
    if run:
      append_run(run, final_index[key])
  return (np.concatenate(windows, axis=0), np.concatenate(validity, axis=0),
          np.concatenate(endings, axis=0))
