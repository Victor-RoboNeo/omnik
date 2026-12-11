The default training entry reads `flashsac.json`. Its `robot_config` selects
the robot; `active_joints` defines the order of observed joint positions,
observed joint velocities and action outputs. An explicit `--robot-config`
overrides the JSON. `fixed_temperature: null` enables adaptive temperature.

Select `replay_type: "standard"` or `"dher"`. Both allocate exactly
`replay_capacity` transitions per GPU. DHER adds generation, episode and
achieved-pose metadata; `resolved_config.json` reports these additional bytes.

The DHER implementation follows dynamic cross-trajectory alignment from
https://openreview.net/forum?id=Byf5-30qFX : match source achieved[p] to donor
desired[q], then rewind both by the same k. It keeps the source's actual
states, actions, collision results, velocity and acceleration rewards. It
replaces the complete continuous donor goal preview in both observations and
recomputes pose rewards, prefix tiers and terminal path bonuses.

Project adaptations are explicit:

- Failure means failure of this task's entire path certificate. An individual
  successful frame does not disqualify an otherwise failed rollout.
- Both hands' position and orientation must meet tier3 tolerances at an
  intersection; a position-only match is insufficient.
- The donor must cover the full source horizon with a nonnegative time offset.
- The completed source episode must remain entirely in replay, with matching
  write generations. Otherwise sampling falls back to ordinary replay.
- Candidate search is bounded and randomized (`dher_candidate_count`, default
  32); it does not enumerate all possible intersections.
- Requested hindsight fraction is `0.8 * (1 - recent_whole_path_success_rate)`
  by default; success rate uses the latest 100 completed local rollouts.

With 1,280,000 entries and 2,048 environments, replay covers 625 vector steps.
Episodes longer than that cannot satisfy the full-history requirement and use
ordinary replay. This conservative restriction prevents a partial history or
single matched endpoint from creating a false whole-path bonus.

Metrics include requested/actual hindsight fractions and match rate. The
environment reward breakdown measures real rollouts; hindsight training
samples are tracked separately through the DHER metrics.
