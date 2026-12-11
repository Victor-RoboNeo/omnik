"""Train and evaluate a FlashSAC joint policy with exact FK rewards."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "disable")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  train = commands.add_parser("train", help="Model-free GPU training; no FK/reward backprop")
  train.add_argument("--input", required=True, help="EEF NPZ, source directory, or dataset root")
  train.add_argument("--robot-config",
    help="Robot JSON; overrides config.robot_config. Relative CLI paths use cwd")
  train.add_argument("--run-dir", required=True)
  train.add_argument("--config",
    help="Training JSON; defaults to package flashsac.json. JSON src/... paths use repo root")
  train.add_argument("--device", default="cuda:0")
  train.add_argument("--num-envs", type=int, help="Environment slots per GPU")
  train.add_argument("--total-steps", type=int, help="Cumulative global transitions across every GPU")
  train.add_argument("--seed", type=int)
  train.add_argument("--resume", help="Optimizer warm restart; replay and episodes are recollected")
  train.add_argument("--deadline-unix-s", type=float,
    help="Stop safely at this absolute Unix timestamp (checked at log boundaries)")
  train.add_argument("--dry-run", action="store_true", help="Validate data on CPU; allocate no GPU replay")
  evaluate = commands.add_parser("evaluate", help="Deterministic full-trajectory evaluation")
  evaluate.add_argument("--checkpoint", required=True)
  evaluate.add_argument("--input", required=True)
  evaluate.add_argument("--robot-config", required=True)
  evaluate.add_argument("--device", default="cuda:0")
  evaluate.add_argument("--num-envs", type=int)
  evaluate.add_argument("--output", help="Evaluation summary JSON")
  evaluate.add_argument("--native-audit", action="store_true", help="Independently verify native FK and sampled edges")
  commands.add_parser("print-config", help="Print complete editable defaults as JSON")
  args = parser.parse_args()
  if args.command == "print-config":
    from .config import load_config

    result = load_config().to_dict()
  elif args.command == "train":
    from .config import load_config

    cfg = load_config(args.config, {"num_envs": args.num_envs,
      "total_steps": args.total_steps, "seed": args.seed,
      "robot_config": args.robot_config})
    if cfg.robot_config is None:
      parser.error("train requires --robot-config or robot_config in the training JSON")
    from .runner import train as train_policy

    result = train_policy(args.input, cfg.robot_config, args.run_dir, cfg,
      device=args.device, resume=args.resume, dry_run=args.dry_run,
      deadline_unix_s=args.deadline_unix_s)
  else:
    from .evaluate import evaluate as evaluate_policy

    result = evaluate_policy(args.checkpoint, args.input, args.robot_config,
      device=args.device, output=args.output, num_envs=args.num_envs,
      native_audit=args.native_audit)
  if int(os.environ.get("RANK", "0")) == 0:
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
