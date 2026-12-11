# Three-tier FK pose rewards

The editable entry is `src/omnik/omni_ik/fk_policy/flashsac.json`, under `reward`.
New training selects `pose_reward_shape: "tanh"` for all six position/orientation
tier components. For each enabled EEF constraint, the environment uses the
largest error across the hands for that metric, then sums the three tiers:

```
x = max(error - full_reward_tolerance, 0) / decay_scale
tier_reward_rate = tier_weight * (1 - tanh(x))
```

The implementation evaluates the equivalent `2 * sigmoid(-2*x)` to avoid
float32 cancellation. Position uses metres and orientation uses the SO(3)
geodesic angle; named degree fields are converted to radians for computation.

| Metric | Tier | Weight | Full reward tolerance | Completion tolerance | Decay scale |
| --- | --- | --- | --- | --- | --- |
| Position | 1 | 0.2 | 0.05 m | 0.05 m | 0.05 m |
| Position | 2 | 0.3 | 0.10 m | 0.10 m | 0.10 m |
| Position | 3 | 0.5 | 0.50 m | 0.50 m | 0.50 m |
| Orientation | 1 | 0.2 | 5 deg | 5 deg | 5 deg |
| Orientation | 2 | 0.3 | 10 deg | 10 deg | 10 deg |
| Orientation | 3 | 0.5 | 90 deg | 90 deg | 90 deg |

Full reward and completion now use identical geometric tolerances within each
tier. Position and orientation dense terms are independent and all three tiers
sum. Completion requires both enabled metrics for every constrained hand;
an average error cannot certify a complete path. The inclusive comparisons
are `error <= tolerance`. Decay scales remain separate parameters, even though
the current selected values equal the corresponding full reward tolerances.

These terms are reward rates. With `scale_dense_by_dt: true`, the logged
weighted contribution is multiplied by `1/fps`. At 30 Hz, each position or
orientation tier's per-transition maximum is 0.006667 / 0.010000 / 0.016667.
Logged means aggregate the separately shaped samples across the logging window
and all environments, before learner reward normalization.

DHER uses the same curve selector and explicit completion thresholds during goal
relabeling. Velocity and acceleration shaping, task masks, collision checks and
reward component names keep their existing semantics. Optional velocity and
acceleration success limits are null in the editable JSON, so they currently
contribute rewards without imposing an additional hard completion threshold.

Whole-path completion pays exactly one event bonus at the final real frame:
`complete_tier1_path_bonus: 50.0`, `complete_tier2_path_bonus: 5.0`, or
`complete_tier3_path_bonus: 1.0`. These bonuses do not stack and are not scaled
by dt. The path's worst passing frame determines its tier. Every real frame
must satisfy its geometric constraints, active joint bounds, optional motion
limits, and collision validation; any failed frame makes the bonus zero.
DHER recomputes the same full-prefix certificate and uses the shared bonus
function. Missing `complete_tier3_path_bonus` in historical configs defaults to
zero, preserving old checkpoint semantics.

For historical configs/checkpoints without `pose_reward_shape`, the dataclass
default is `inverse_quadratic`. New training through the package JSON explicitly
uses `tanh`. Resume still checks the reward configuration; an old critic cannot
silently resume with a different reward definition. Use a new run for the new
reward. Existing 72-hour jobs use their frozen launch snapshots and do not
pick up edits to this repository automatically.
