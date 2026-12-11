# Overlapping three-tier pose shaping

Select `flashsac_overlap.json` explicitly with `--config`. The existing default
profile and already running experiments retain their previous configuration.

Each scalar pose metric still sums three bounded tanh components:

```
x_i = max(error - tolerance_i, 0) / decay_i
r_i = weight_i * 2 * sigmoid(-2 * x_i)
pose_reward_rate = r_1 + r_2 + r_3
```

The tighter tiers use `decay_i = tolerance_(i+1) - tolerance_i`. Thus, when a
looser tier reaches its full-score plateau, its tighter neighbor is already at
23.84% of its own maximum reward and 42.00% of its maximum slope. Its signal
continues as the loose component becomes flat.

| Metric | Tier | Full score and completion | Decay | Weight |
| --- | --- | --- | --- | --- |
| Position | 1 | 0.05 m | 0.05 m | 0.2 |
| Position | 2 | 0.10 m | **0.40 m** | 0.3 |
| Position | 3 | 0.50 m | 0.50 m | 0.5 |
| Orientation | 1 | 5 degrees | 5 degrees | 0.2 |
| Orientation | 2 | 10 degrees | **80 degrees** | 0.3 |
| Orientation | 3 | 90 degrees | 90 degrees | 0.5 |

For each enabled scalar metric, holding all other terms fixed, its summed pose
reward strictly increases as error decreases outside the Tier 1 tolerance.
Inside that final tolerance the metric retains its configured full-score
plateau. The curve is continuous; hard plateau boundaries do not require equal
one-sided derivatives. This does not impose monotonic training curves or
monotonic total transition rewards when other errors, motion or collisions
change simultaneously.

The complete criteria, weights, path bonuses 50/5/1, collision certificates,
velocity and acceleration rewards, worst-hand aggregation, dense dt scaling,
reward normalization, BC and adaptive temperature keep their previous meanings.
DHER applies the same configured reward function when relabeling; terminal
completion still requires the complete real source prefix.

The two additional 72-hour experiments copy the corresponding existing standard
and DHER configurations and change only the two bold decay settings. They start
with fresh policies and replay, using four GPUs and 2048 environments per GPU.

