"""Physical-unit handoff and real reward consistency for the overlap profile."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from omnik.omni_ik.env.fk_rewards import compute_fk_reward
from omnik.omni_ik.fk_policy.config import load_config
from omnik.omni_ik.fk_policy.dher import DHERReplayBuffer


PROFILE = Path(__file__).resolve().parents[1] / "fk_policy/flashsac_overlap.json"


def pose_case(positions, degrees, cfg):
    positions = torch.as_tensor(positions, dtype=torch.float32)
    degrees = torch.as_tensor(degrees, dtype=torch.float32)
    n = positions.numel()
    achieved = torch.zeros(n, 2, 7)
    achieved[..., 0] = positions[:, None]
    angles = torch.deg2rad(degrees)[:, None] / 2
    achieved[..., 3] = torch.cos(angles)
    achieved[..., 5] = torch.sin(angles)
    desired = torch.zeros(n, 2, 11)
    desired[..., 3:9] = torch.tensor([1., 0., 0., 1., 0., 0.])
    desired[..., 9:11] = 1
    q = torch.zeros(n, 14)
    result = compute_fk_reward(
        achieved, desired, q, q, q, torch.ones(n, dtype=torch.bool), q,
        torch.ones(14), -torch.ones(14), torch.ones(14),
        torch.ones(n, dtype=torch.bool), True, 1 / 30, cfg,
    )
    return result, achieved, desired


def test_profile_changes_only_two_decay_scales():
    baseline = load_config().to_dict()
    overlap = load_config(PROFILE).to_dict()
    assert {k: v for k, v in baseline.items() if k != "reward"} == {
        k: v for k, v in overlap.items() if k != "reward"
    }
    changes = {k: v for k, v in overlap["reward"].items()
               if v != baseline["reward"][k]}
    assert changes == {"position_decay_tier2_m": .4,
                       "orientation_decay_tier2_deg": 80.}


@pytest.mark.parametrize("metric,unit", [("position", "m"), ("orientation", "deg")])
def test_tighter_tiers_are_active_at_looser_full_score_boundary(metric, unit):
    cfg = load_config(PROFILE).reward
    for tier in (1, 2):
        tight = getattr(cfg, f"{metric}_full_reward_tier{tier}_{unit}")
        loose = getattr(cfg, f"{metric}_full_reward_tier{tier + 1}_{unit}")
        decay = getattr(cfg, f"{metric}_decay_tier{tier}_{unit}")
        assert decay == pytest.approx(loose - tight)
        excess = (loose - tight) / decay
        # A handoff must already have substantial signal, not merely be nonzero.
        assert 1 - math.tanh(excess) >= .23
        assert 1 / math.cosh(excess) ** 2 >= .41


@pytest.mark.parametrize("metric", ["position", "orientation"])
def test_actual_fp32_pose_reward_has_no_flat_gap_before_tier1(metric):
    cfg = load_config(PROFILE).reward
    if metric == "position":
        errors = .05 + torch.arange(1, 2001) * .001
        result, _, _ = pose_case(errors, torch.zeros_like(errors), cfg)
    else:
        errors = 5 + torch.arange(1, 1751) * .1
        result, _, _ = pose_case(torch.zeros_like(errors), errors, cfg)
    values = result[f"{metric}_reward"]
    assert torch.isfinite(values).all()
    assert (values[:-1] > values[1:]).all()


@pytest.mark.parametrize("metric", ["position", "orientation"])
def test_full_score_plateau_and_completion_thresholds_are_preserved(metric):
    cfg = load_config(PROFILE).reward
    if metric == "position":
        result, _, _ = pose_case([0., .02, .049, .051, .101, .501], [0.] * 6, cfg)
    else:
        result, _, _ = pose_case([0.] * 6, [0., 2., 4.9, 5.1, 10.1, 90.1], cfg)
    torch.testing.assert_close(result[f"{metric}_reward"][:3], torch.ones(3))
    assert result["complete_tier"].tolist() == [1, 1, 1, 2, 3, 0]


@pytest.mark.parametrize("metric", ["position", "orientation"])
def test_handoff_interval_has_a_quantitative_reward_difference(metric):
    cfg = load_config(PROFILE).reward
    if metric == "position":
        errors = .1 + torch.arange(401) * .001
        result, _, _ = pose_case(errors, torch.zeros_like(errors), cfg)
        lower_gain = .3 / .4 / math.cosh(1) ** 2 * .001
    else:
        errors = 10 + torch.arange(801) * .1
        result, _, _ = pose_case(torch.zeros_like(errors), errors, cfg)
        lower_gain = .3 / 80 / math.cosh(1) ** 2 * .1
    gains = result[f"{metric}_reward"][:-1] - result[f"{metric}_reward"][1:]
    assert gains.min().item() >= .99 * lower_gain


def test_dher_relabeling_matches_actual_overlap_environment_reward():
    cfg = load_config(PROFILE).reward
    result, achieved, desired = pose_case(
        [.04, .08, .2, .49, .6, 1.5], [4., 8., 45., 89., 100., 180.], cfg,
    )
    env = SimpleNamespace(
        num_envs=1, num_eefs=2, future_steps=5,
        targets=desired[:2, None].expand(2, 4, 2, 11).clone(),
        lengths=torch.tensor([4, 4]), reward_config=cfg, dt=1 / 30,
        position_scale_m=2.,
    )
    buffer = DHERReplayBuffer(40, 2 + 18 + 5 * 2 * 11 + 4, 1, "cpu", env=env,
                              candidate_count=32, hindsight_probability=.8)
    position, orientation, tier = buffer._pose_terms(achieved, desired)
    torch.testing.assert_close(position, result["position_reward"])
    torch.testing.assert_close(orientation, result["orientation_reward"])
    torch.testing.assert_close(tier, result["complete_tier"])
    assert tier.tolist() == [1, 2, 3, 3, 0, 0]
