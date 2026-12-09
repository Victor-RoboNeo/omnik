# Independent GPU trajectory IK

Run on BASAL inside a Slurm GPU allocation:

```bash
bash script/process_mjlab_gpu.sh INPUT_H5 NEW_OUTPUT_DIR
```

The independent `python -m omnik.omni_ik build_mjlab_gpu` command also accepts
preprocessed EEF NPZ files. Existing CPU commands and input data are unchanged.

The script splits relative EEF deltas at 2 cm / 3 degrees, assigns an explicit
60 Hz clock, integrates the complete target trajectory from default-pose FK,
then resamples to 30 Hz. Adjacent targets and accepted actual FK endpoints must
remain within 4 cm / 7 degrees. Default absolute per-frame acceptance remains
15 mm / 1 degree. Change `NODE_MM` / `NODE_DEG` when a tighter outer bound is
required; the numerical IK uses at most 1 mm / 0.2 degrees internally.

The GPU numerical solver follows `RobotModel.refine` by default:

- Normalize both residuals and Jacobian rows by the inner position/rotation
  tolerances. Run the small normal solve in float64, retaining float32 FK and
  Jacobians. The diagonal damping is 0.05; `--damping` is its square root.
- Scale the complete update proportionally to a maximum coordinate step of
  0.12, then take the first improving scale among 1, 1/2, 1/4, 1/8, 1/16.
  A seed with no improving update stops numerically.
- Preserve every possibly inner-converged iterate, including iteration zero
  and the final iteration. Native MuJoCo selects the first pose-converged,
  collision-valid state in iteration order. If none passes, return the final
  numerical state for the usual outer acceptance check.
- Alternate exact targets and small random target perturbations, with default
  radius 3 mm / 0.5 degrees (`SAMPLE_MM` / `SAMPLE_DEG`). Always validate
  candidates against the original fixed target, not the perturbed target.

There is no collision gradient in this method. Collision clearance, swept edges,
velocity/acceleration limits and graph DP use the existing native checks.
The previous-frame penalty defaults to zero, matching CPU refine; explicit
`--temporal-weight`, residual weights or damping options change that default
numerical behavior. Frame reference velocity windows remain independent of
iteration step scaling.

CUDA graph replay uses fixed-shape masked updates and full iteration histories;
there is no host synchronization inside an iteration. Native feasibility
selection runs after the batch transfer. `--no-cuda-graph` enables eager debugging.
Backend statistics include native selection time/checks and the number of
earlier intermediate states selected. Source histories, native checking and
five trial steps add work; actual speed and success rate must be measured.

Existing append-only candidate recovery and exact finite-graph DP remain in
place. The graph optimum is only over the sampled candidates, and a failed
sampled graph does not prove physical infeasibility.
