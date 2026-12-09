"""CLI for the self-contained GPU IK builder; no CUDA import at parser time."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import load_config


def add_parser(commands):
  parser = commands.add_parser("build_gd", aliases=["build-gd"],
                               help="Continuous dual-EEF GPU IK with a shared multi-GPU episode queue")
  parser.add_argument("--robot", required=True)
  parser.add_argument("--input", required=True)
  parser.add_argument("--output", required=True, help="Builder root for joints/ and summary.json; process_gd.sh derives this automatically")
  parser.add_argument("--config", help="Flat GD configuration JSON; explicit CLI values take precedence")
  parser.add_argument("--devices", "--gpus", nargs="+", default=None,
                      help="CUDA devices or indices, e.g. cuda:0 cuda:1 or 0,1; respects CUDA_VISIBLE_DEVICES")
  parser.add_argument("--device", help="Single-GPU shorthand; mutually exclusive with --devices")
  parser.add_argument("--input-basis", choices=("pico", "robot"), default=None)
  parser.add_argument("--startup", choices=("solve_first_target", "require_default_at_first_target"), default=None)
  parser.add_argument("--initial-qpos", default=None, help="NPY hard first-frame anchor")
  for name in ("slots", "iteration-chunk", "reach-iterations", "smooth-iterations",
               "retry-iterations", "retries", "rollback-window", "max-rollbacks",
               "validation-workers", "edge-substeps", "max-frames", "seed"):
    parser.add_argument(f"--{name}", type=int, default=None)
  for name in ("fps", "position-tolerance", "orientation-tolerance-deg", "posture-weight",
               "acceleration-weight", "torso-weight", "smooth-task-metric-weight",
               "damping", "damping-min", "damping-max", "max-step-fraction"):
    parser.add_argument(f"--{name}", type=float, default=None)
  for name in ("max-velocity", "max-acceleration", "acceleration-scale"):
    parser.add_argument(f"--{name}", type=float, nargs="+", default=None,
                        help="Positive scalar or full-nv / active-joint vector")
  parser.add_argument("--require-velocity-limits", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument("--require-dual-full-pose", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None,
                      help="Capture fixed iteration chunks; unsupported captures use eager CUDA and record the reason")
  choice = parser.add_mutually_exclusive_group()
  choice.add_argument("--overwrite", "--force", dest="overwrite", action="store_true")
  choice.add_argument("--resume", action="store_true")
  parser.add_argument("--dry-run", action="store_true", help="Validate paths, model and targets without initializing CUDA")
  return parser


def _devices(values):
  result = []
  for value in values:
    for item in value.split(","):
      item = item.strip()
      result.append(f"cuda:{item}" if item.isdigit() else item)
  return tuple(result)


def run(args):
  from .build import build_gd_directory

  data = vars(args).copy()
  if data.get("device") is not None and data.get("devices") is not None:
    raise ValueError("Choose --device or --devices")
  overrides = {key: value for key, value in data.items()
               if key not in {"command", "robot", "input", "output", "config", "overwrite",
                              "resume", "dry_run", "device", "orientation_tolerance_deg"}}
  if data.get("device") is not None:
    overrides["devices"] = _devices([data["device"]])
  elif data.get("devices") is not None:
    overrides["devices"] = _devices(data["devices"])
  if data.get("orientation_tolerance_deg") is not None:
    overrides["orientation_tolerance"] = float(np.deg2rad(data["orientation_tolerance_deg"]))
  config = load_config(args.config, overrides)
  report = build_gd_directory(args.robot, args.input, args.output, config=config,
                              overwrite=args.overwrite, resume=args.resume, dry_run=args.dry_run)
  print(json.dumps(report, indent=2, allow_nan=False), flush=True)
  return 2 if report.get("failures") or report.get("worker_errors") else 0
