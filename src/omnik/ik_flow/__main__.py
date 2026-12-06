"""Run directly: python -m omnik.ik_flow train/infer/eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_training_data
from .train import evaluate_flow, load_flow_policy, train_flow_policy


def main(argv=None):
  parser = argparse.ArgumentParser(description="State history + EEF trajectory -> joint-goal sequence with flow-matching IL")
  commands = parser.add_subparsers(dest="command", required=True)
  train = commands.add_parser("train", help="CFM and differentiable closed-loop IL; torchrun enables DDP")
  train.add_argument("--dataset", required=True)
  train.add_argument("--robot-config")
  train.add_argument("--output", required=True)
  train.add_argument("--steps", type=int, default=200000, help="Total optimizer updates")
  train.add_argument("--batch-size", type=int, default=2048, help="Minibatch per GPU/rank")
  train.add_argument("--history-length", type=int, default=10, help="Past states including the current frame")
  train.add_argument("--trajectory-length", type=int, default=5)
  train.add_argument("--hidden-dims", nargs="+", type=int, default=[2048, 1024, 512, 256])
  train.add_argument("--latent-dim", type=int, default=32)
  train.add_argument("--flow-steps", type=int, default=16)
  train.add_argument("--lr", type=float, default=2e-4)
  train.add_argument("--weight-decay", type=float, default=1e-4)
  train.add_argument("--save-interval", type=int, default=1000)
  train.add_argument("--log-interval", type=int, default=100)
  train.add_argument("--evaluation-batch-size", type=int, default=128)
  train.add_argument("--seed", type=int, default=0)
  train.add_argument("--device", default="cuda")
  train.add_argument("--resume")
  train.add_argument("--init-checkpoint", help="Initialize a new run from matching weights; use a fresh optimizer")
  train.add_argument("--rollout-horizon", type=int, default=8, help="Generated-feedback control steps per auxiliary training rollout; 0 disables")
  train.add_argument("--rollout-batch-size", type=int, default=32, help="Auxiliary rollout starts per GPU, independent of the CFM batch")
  train.add_argument("--rollout-weight", type=float, default=.1)
  train.add_argument("--rollout-position-weight", type=float, default=1.)
  train.add_argument("--rollout-orientation-weight", type=float, default=1.)
  train.add_argument("--rollout-velocity-weight", type=float, default=.1)
  train.add_argument("--rollout-acceleration-weight", type=float, default=.01)
  train.add_argument("--rollout-joint-limit-weight", type=float, default=.1)
  train.add_argument("--rollout-checkpoint-flow", action=argparse.BooleanOptionalAction, default=True,
                     help="Recompute flow activations during backward to reduce rollout memory")
  train.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=None,
                     help="Compile condition encoder and flow velocity; enabled on CUDA by default")
  infer = commands.add_parser("infer", help="Read state history/EEF trajectory NPZ and emit one matching joint-goal sequence")
  infer.add_argument("--checkpoint", required=True)
  infer.add_argument("--input", required=True, help="NPZ: state[B,H,2nv] oldest to current, trajectory[B,L,G], optional trajectory_mask[B,L]")
  infer.add_argument("--output", required=True)
  infer.add_argument("--device", default="cpu")
  infer.add_argument("--flow-steps", type=int)
  evaluate = commands.add_parser("eval", help="Heldout first-step, joint-chunk and generated-feedback trajectory evaluation")
  evaluate.add_argument("--checkpoint", required=True)
  evaluate.add_argument("--dataset", required=True)
  evaluate.add_argument("--robot-config")
  evaluate.add_argument("--output", required=True)
  evaluate.add_argument("--batch-size", type=int, default=128)
  evaluate.add_argument("--device", default="cuda")
  args = vars(parser.parse_args(argv))
  command = args.pop("command")
  if command == "train":
    dataset, output = args.pop("dataset"), args.pop("output")
    train_flow_policy(dataset, output, **args)
  elif command == "infer":
    model, _ = load_flow_policy(args["checkpoint"], device=args["device"])
    with np.load(Path(args["input"]).expanduser(), allow_pickle=False) as source:
      state = torch.as_tensor(source["state"], dtype=torch.float32, device=args["device"])
      trajectory = torch.as_tensor(source["trajectory"], dtype=torch.float32, device=args["device"])
      mask = (torch.as_tensor(source["trajectory_mask"], dtype=torch.float32, device=args["device"])
              if "trajectory_mask" in source else None)
    with torch.no_grad():
      action = model.sample_normalized(state, trajectory, mask, num_flow_steps=args["flow_steps"])
      joint = action * model.action_scale + model.action_offset
    output_mask = mask if mask is not None else trajectory.new_ones(trajectory.shape[:2])
    destination = Path(args["output"]).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, joint_goal=joint.cpu().numpy(), normalized_action=action.cpu().numpy(),
             joint_goal_mask=output_mask.cpu().numpy(),
             command_semantics=np.asarray("joint_position_goal"),
             position_chart=np.asarray("neutral_tangent_displacement"),
             dt=np.asarray(model.spec["dt"]),
             history_length=np.asarray(model.spec["history_length"]),
             prediction_length=np.asarray(model.spec["prediction_length"]),
             target_time_offsets_s=np.arange(1, model.spec["prediction_length"] + 1) * model.spec["dt"])
    print(json.dumps({"output": str(destination), "joint_goal_shape": list(joint.shape)}))
  else:
    model, saved = load_flow_policy(args["checkpoint"], device=args["device"])
    dataset = load_training_data(args["dataset"], trajectory_length=model.spec["trajectory_length"],
      history_length=model.spec["history_length"],
      seed=saved["training_config"]["seed"], robot_config=args["robot_config"])
    if dataset.model_spec(hidden_dims=model.spec["hidden_dims"], latent_dim=model.spec["latent_dim"],
                          flow_steps=model.spec["flow_steps"]) != model.spec:
      raise ValueError("Evaluation data/robot/normalization differs from the checkpoint")
    tensors = {key: torch.as_tensor(value, dtype=torch.float32, device=args["device"])
               for key, value in {"state": dataset.history, "trajectory": dataset.trajectory,
                                  "mask": dataset.trajectory_mask, "target": dataset.target_action,
                                  "target_mask": dataset.target_mask}.items()}
    result = evaluate_flow(model, dataset, tensors, batch_size=args["batch_size"],
                           seed=saved["training_config"]["seed"])
    destination = Path(args["output"]).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(destination), "cfm_loss": result["cfm_loss"],
                       "teacher_forced": result["teacher_forced"],
                       "teacher_forced_chunk": result["teacher_forced_chunk"]}))


if __name__ == "__main__":
  main()
