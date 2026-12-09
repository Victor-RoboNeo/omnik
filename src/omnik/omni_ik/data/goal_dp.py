"""Exact K-best search on a finite, second-order layered candidate graph.

Keeping the K best prefixes for every ordered pair of consecutive candidates
is sufficient because future costs and feasibility depend only on that pair.
No beam or other heuristic pruning is performed. This guarantee concerns the
supplied finite graph, not the continuous configuration space that sampled it.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import nsmallest

import numpy as np

from omnik.omni_ik.data.search import (
  SearchBudgetExceeded,
  TrajectorySearchError,
  _positive_integer,
)


@dataclass(slots=True)
class _Prefix:
  cost: float
  candidate: int
  previous: _Prefix | None
  lex_rank: int = 0


def _cost_array(value, shape, label):
  array = np.asarray(value, dtype=float)
  if array.shape != shape:
    raise ValueError(f"{label} must have shape {shape}")
  if np.isnan(array).any() or np.isneginf(array).any() or (array < 0).any():
    raise ValueError(f"{label} must contain nonnegative costs or positive infinity")
  return array


def _sum_cost(*values):
  cost = sum(values)
  if not np.isfinite(cost):
    raise ValueError("Finite path costs overflowed; scale the graph costs")
  return cost


def _rank_prefixes(states):
  """Assign lexicographic ranks without materializing full prefix paths."""
  prefixes = [prefix for entries in states.values() for prefix in entries]
  prefixes.sort(key=lambda item: (item.previous.lex_rank, item.candidate))
  for rank, prefix in enumerate(prefixes):
    prefix.lex_rank = rank


def _path(prefix):
  indices = []
  while prefix is not None:
    indices.append(prefix.candidate)
    prefix = prefix.previous
  return np.asarray(indices[::-1], dtype=np.int64)


def solve_layered_graph(
  layer_sizes,
  edge_costs,
  node_costs,
  triple_cost,
  *,
  top_k=1,
  max_transitions=2000000,
):
  """Return the exact K lowest-cost complete paths, with deterministic ties.

  ``edge_costs[t][i, j]`` joins layers ``t`` and ``t+1``; positive infinity
  forbids an edge or node. ``triple_cost(t, h, i, j)`` returns a nonnegative
  cost, or infinity for a forbidden acceleration transition, with ``t >= 2``
  denoting the last layer. Costs add one term per node, edge and triple.

  The budget counts finite initial edges and evaluated reachable triples,
  once per candidate triple, independently of K. Exhaustion raises instead
  of returning a partial path or an optimality certificate. Returned paths
  contain candidate indices; equal-cost paths use lexicographic ordering.
  ``pair_states`` counts the retained pair states across all layers.
  """
  top_k = _positive_integer(top_k, "top_k")
  max_transitions = _positive_integer(max_transitions, "max_transitions")
  sizes = [_positive_integer(size, "layer size") for size in layer_sizes]
  if not sizes:
    raise ValueError("The graph needs at least one layer")
  if not callable(triple_cost):
    raise ValueError("triple_cost must be callable")
  frames = len(sizes)
  if len(node_costs) != frames or len(edge_costs) != frames - 1:
    raise ValueError(
      "Provide one node vector per layer and one matrix per adjacent pair"
    )
  nodes = [
    _cost_array(cost, (size,), f"node_costs[{t}]")
    for t, (size, cost) in enumerate(zip(sizes, node_costs, strict=True))
  ]
  edges = [
    _cost_array(cost, (sizes[t], sizes[t + 1]), f"edge_costs[{t}]")
    for t, cost in enumerate(edge_costs)
  ]
  transitions = 0
  pair_states = 0

  def diagnostics(frame):
    return dict(
      frames=frames,
      failure_frame=frame,
      transitions=transitions,
      max_transitions=max_transitions,
      pair_states=pair_states,
      global_optimum_certified=False,
      optimality_scope="supplied finite candidate graph",
    )

  def visit(frame):
    nonlocal transitions
    if transitions >= max_transitions:
      raise SearchBudgetExceeded(
        "Exact graph search exceeded max_transitions; no optimum was certified",
        diagnostics(frame),
      )
    transitions += 1

  def no_path(frame):
    raise TrajectorySearchError(
      f"No complete path in the supplied candidate graph at frame {frame}; "
      "this does not establish continuous-space infeasibility",
      diagnostics(frame),
    )

  first = {
    i: _Prefix(float(cost), i, None, i)
    for i, cost in enumerate(nodes[0])
    if np.isfinite(cost)
  }
  if not first:
    no_path(0)
  if frames == 1:
    result = nsmallest(
      top_k, first.values(), key=lambda item: (item.cost, item.lex_rank)
    )
    return dict(
      paths=[_path(item) for item in result],
      costs=[item.cost for item in result],
      transitions=0,
      pair_states=0,
    )

  states = {}
  for i, prefix in first.items():
    for j in range(sizes[1]):
      edge, node = float(edges[0][i, j]), float(nodes[1][j])
      if not np.isfinite(edge) or not np.isfinite(node):
        continue
      visit(1)
      states[i, j] = [_Prefix(_sum_cost(prefix.cost, edge, node), j, prefix)]
  pair_states += len(states)
  if not states:
    no_path(1)
  _rank_prefixes(states)

  for t in range(2, frames):
    proposals = {}
    for (h, i), entries in states.items():
      for j in range(sizes[t]):
        edge, node = float(edges[t - 1][i, j]), float(nodes[t][j])
        if not np.isfinite(edge) or not np.isfinite(node):
          continue
        visit(t)
        triple = _cost_array(triple_cost(t, h, i, j), (), "triple_cost").item()
        if not np.isfinite(triple):
          continue
        destination = proposals.setdefault((i, j), [])
        for prefix in entries:
          destination.append(
            _Prefix(_sum_cost(prefix.cost, edge, node, triple), j, prefix)
          )
    states = {
      pair: nsmallest(
        top_k, entries, key=lambda item: (item.cost, item.previous.lex_rank)
      )
      for pair, entries in proposals.items()
    }
    pair_states += len(states)
    if not states:
      no_path(t)
    _rank_prefixes(states)

  result = nsmallest(
    top_k,
    (prefix for entries in states.values() for prefix in entries),
    key=lambda item: (item.cost, item.lex_rank),
  )
  return dict(
    paths=[_path(item) for item in result],
    costs=[item.cost for item in result],
    transitions=transitions,
    pair_states=pair_states,
  )
