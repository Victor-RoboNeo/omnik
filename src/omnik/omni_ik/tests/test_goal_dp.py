"""Exact second-order graph search compared with exhaustive enumeration."""

import itertools
import unittest

import numpy as np

from omnik.omni_ik.data.goal_dp import solve_layered_graph
from omnik.omni_ik.data.search import SearchBudgetExceeded, TrajectorySearchError


def _enumerate(sizes, edges, nodes, triple):
  paths = []
  for path in itertools.product(*(range(size) for size in sizes)):
    cost = sum(nodes[t][index] for t, index in enumerate(path))
    cost += sum(edges[t][path[t], path[t + 1]] for t in range(len(path) - 1))
    cost += sum(triple(t, *path[t - 2 : t + 1]) for t in range(2, len(path)))
    if np.isfinite(cost):
      paths.append((float(cost), path))
  return sorted(paths)


class GoalDPTests(unittest.TestCase):
  def assert_exhaustive(self, sizes, edges, nodes, triple, top_k):
    expected = _enumerate(sizes, edges, nodes, triple)[:top_k]
    actual = solve_layered_graph(sizes, edges, nodes, triple, top_k=top_k)
    np.testing.assert_allclose(actual["costs"], [cost for cost, _ in expected])
    self.assertEqual(
      [tuple(path) for path in actual["paths"]], [path for _, path in expected]
    )
    return actual

  def test_matches_exhaustive_random_graphs_and_k_best(self):
    for seed in range(5):
      rng = np.random.default_rng(seed)
      sizes = [2, 3, 2, 3, 2]
      nodes = [rng.uniform(0, 0.1, size) for size in sizes]
      edges = [
        rng.uniform(0, 1, (a, b)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
      ]
      triples = {
        t: rng.uniform(0, 1, (sizes[t - 2], sizes[t - 1], sizes[t]))
        for t in range(2, len(sizes))
      }
      edges[1][1, 0] = np.inf
      triples[3][0, 1, 2] = np.inf
      self.assert_exhaustive(
        sizes, edges, nodes, lambda t, h, i, j, triples=triples: triples[t][h, i, j], 9
      )

  def test_acceleration_must_be_checked_in_second_order_state(self):
    sizes = [2, 1, 1, 1]
    nodes = [np.asarray([0.0, 1.0]), np.zeros(1), np.zeros(1), np.zeros(1)]
    edges = [np.zeros((a, b)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]

    def triple(t, h, i, j):
      return np.inf if t == 2 and h == 0 else 0.0

    result = self.assert_exhaustive(sizes, edges, nodes, triple, 4)
    np.testing.assert_array_equal(result["paths"][0], [1, 0, 0, 0])

  def test_equal_cost_ties_use_full_path_lexicographic_order(self):
    sizes = [3, 2, 3, 2, 2]
    nodes = [np.zeros(size) for size in sizes]
    edges = [np.zeros((a, b)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
    self.assert_exhaustive(sizes, edges, nodes, lambda *args: 0.0, 13)

  def test_single_and_two_layer_graphs(self):
    self.assert_exhaustive([3], [], [np.asarray([1.0, np.inf, 0.0])], lambda *x: 0, 5)
    self.assert_exhaustive(
      [2, 2],
      [np.asarray([[0.5, np.inf], [0.0, 0.0]])],
      [np.asarray([0.0, 0.1]), np.asarray([1.0, 0.0])],
      lambda *x: 0,
      9,
    )

  def test_budget_exhaustion_does_not_return_partial_certificate(self):
    with self.assertRaises(SearchBudgetExceeded) as context:
      solve_layered_graph(
        [2, 2, 2],
        [np.zeros((2, 2))] * 2,
        [np.zeros(2)] * 3,
        lambda *x: 0.0,
        max_transitions=5,
      )
    diagnostics = context.exception.diagnostics
    self.assertEqual(diagnostics["transitions"], 5)
    self.assertFalse(diagnostics["global_optimum_certified"])
    self.assertEqual(diagnostics["failure_frame"], 2)

  def test_exact_budget_boundary_succeeds(self):
    result = solve_layered_graph(
      [1, 1, 1],
      [np.zeros((1, 1))] * 2,
      [np.zeros(1)] * 3,
      lambda *x: 0.0,
      max_transitions=2,
    )
    self.assertEqual(result["transitions"], 2)
    self.assertEqual(result["pair_states"], 2)

  def test_no_path_reports_sampled_graph_infeasibility_only(self):
    with self.assertRaises(TrajectorySearchError) as context:
      solve_layered_graph(
        [1, 1, 1],
        [np.zeros((1, 1))] * 2,
        [np.zeros(1)] * 3,
        lambda *x: np.inf,
      )
    self.assertIn("candidate graph", str(context.exception))
    self.assertFalse(context.exception.diagnostics["global_optimum_certified"])
    self.assertEqual(context.exception.diagnostics["failure_frame"], 2)

  def test_invalid_costs_and_shapes_are_rejected(self):
    cases = [
      ([0], [], [np.zeros(0)], lambda *x: 0),
      ([1], [], [np.asarray([-1.0])], lambda *x: 0),
      ([1], [], [np.asarray([np.nan])], lambda *x: 0),
      ([1, 1], [np.zeros((1, 2))], [np.zeros(1)] * 2, lambda *x: 0),
      ([1, 1, 1], [np.zeros((1, 1))] * 2, [np.zeros(1)] * 3, lambda *x: -1.0),
    ]
    for args in cases:
      with self.subTest(args=args), self.assertRaises(ValueError):
        solve_layered_graph(*args)
    with self.assertRaises(ValueError):
      solve_layered_graph([1], [], [np.zeros(1)], lambda *x: 0, top_k=True)


if __name__ == "__main__":
  unittest.main()
