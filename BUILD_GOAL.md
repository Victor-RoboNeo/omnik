# build_goal

`build_goal` maps relative EEF increments into the robot basis once, integrates
every increment (including the first) from the robot default-pose FK, and keeps
the resulting absolute world-frame goals fixed. It integrates before temporal
resampling. Absolute/world input is used directly. An explicit `--initial-qpos`
is a hard first-frame anchor and must satisfy that first goal; otherwise the
first frame is solved by IK like the other frames.

```sh
.venv/bin/python -m omnik.omni_ik build_goal \
  --robot src/omnik/ik_gen/examples/t1_bimanual_home.json \
  --input /home/dodo/victor/omnik_ws/datasets/data_h5/check/npz \
  --input-basis pico \
  --output /home/dodo/victor/omnik_ws/datasets/data_h5/check/build_goal \
  --fps 30 --candidates 16 --attempts-per-frame 64 --passes 2 \
  --retry-rounds 3 --retry-min-candidates 16 --retry-window 2 \
  --top-k 1 --nodes 1 --seed 0
```

The output directory contains `joints/<episode>.npz`,
`libraries/<episode>.npz` (frame candidates and verified adjacent edges), and
`summary.json` (successes and failures). Joint-path NPZ fields follow the existing
training schema. The output directory must be new or its files require
`--overwrite`. A file input uses the same directory layout. `--max-frames N`
selects an explicit resampled prefix for a bounded experiment; omit it for a
whole-episode solve.

Candidates come from diverse numerical IK seeds, optional `--library` retrieval,
and forward/backward sweeps. Every candidate is accepted against the original
fixed absolute goal. All adjacent candidate pairs are checked for joint velocity,
collision and interpolated EEF constraints. An exact second-order dynamic program
searches the retained finite graph while enforcing acceleration constraints. It
retains exact `--top-k` histories per pair-state and uses no beam. `--candidates`,
sampling budgets and IK seeds still limit which configurations enter the graph.

Supplemental sampling is enabled by default with `--retry-rounds 3`. Initial
sampling uses `--attempts-per-frame 64` attempts per selected frame per pass;
the three additional rounds use 128, 256 and 512 new attempts respectively.
Thus these are appended attempt budgets, not cumulative totals. `--passes`
also applies to each supplemental round, alternating forward and backward
sweeps. Set `--retry-rounds 0` to use only the initial sampling and search.

Recovery selects only frames with fewer than `--retry-min-candidates` retained
solutions (default: `--candidates`, allowable range 1 through `--candidates`)
and frames near a detected path disconnection. Set `--retry-min-candidates 1`
to repair only empty layers and connectivity rather than spend rounds filling
the requested candidate count. A hard first-frame `--initial-qpos` anchor is
exempt from candidate-count filling. When all frame layers contain
solutions but no complete path exists, the solver supplements the failing
edge or acceleration triple and the surrounding `--retry-window` frames
(default: two extra frames on each side), then reruns exact whole-graph DP.
Targets, timestamps, tolerances and motion limits stay fixed throughout.

Existing candidates survive every supplemental round; unchanged frames and
their checked edges are reused. `--candidates` bounds initial retention and
the new candidates added in one supplemental round, so recovered layers may
grow beyond the initial count. Each round can add at most `--candidates`
retained candidates per selected frame. The optimality certificate applies
to the final expanded finite graph. Retry history is stored in output
metadata and exposed as `recovery` in successful summary entries; failures
include their recovery diagnostics. An underfilled but connected final graph
may still produce a valid path after the configured rounds are exhausted.

The optimality claim applies only to that retained finite candidate graph and its
checked edges, with the configured additive objective. It does not certify the
global optimum in continuous robot configuration space or enumerate every IK
solution. Exhausting `--max-edge-evaluations` or `--max-transitions` fails the episode
without an optimality claim. These two budgets are episode-wide across all
recovery rounds and are never silently increased or reset. Input errors and
independent final-validation failures are not retried. No path in this graph does not prove physical
infeasibility. Collision checks reuse the robot validator's adaptive swept
geometric checks and motion bounds. EEF interpolation constraints are checked at
finite interior samples. Neither establishes dynamic balance.

Default hard absolute tolerances are 1 cm and 2 degrees. `--position-radius` and
`--orientation-radius-deg` perturb IK proposals only; acceptance always checks the
unperturbed goal. Velocity/acceleration limits default to the robot config and
may be overridden. Cost weights are available for tracking, posture, velocity
and acceleration. Endpoint rates do not imply an unprovided at-rest boundary.

The existing `check/npz` data may already contain translation/rotation splitting
from upstream preprocessing. This command preserves the integrated trajectory of
the input it receives; it cannot reconstruct an unsplit raw trajectory from an
already altered NPZ. To compare directly against raw data, prepare unsplit deltas
and original timestamps, then let this command integrate and resample them.
