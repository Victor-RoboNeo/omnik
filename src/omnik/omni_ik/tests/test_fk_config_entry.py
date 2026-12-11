"""Robot JSON selection and caller-independent training entry points."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from omnik.omni_ik.fk_policy import config as config_module


def _config(tmp_path, robot_config=None):
  path = tmp_path / "train.json"
  path.write_text(json.dumps({"robot_config": robot_config}))
  return path


@pytest.mark.parametrize("value", ["", "  ", 1, False, [], {}])
def test_robot_config_rejects_invalid_values(value):
  with pytest.raises(ValueError, match="nonempty string or null"):
    config_module.TrainConfig(robot_config=value).validate()


def test_robot_config_may_be_unspecified(tmp_path):
  assert config_module.load_config(_config(tmp_path)).robot_config is None


def test_default_json_is_read_independently_of_cwd(tmp_path, monkeypatch):
  path = _config(tmp_path, "robot.json")
  monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", path)
  other = tmp_path / "other"
  other.mkdir()
  monkeypatch.chdir(other)
  config = config_module.load_config()
  assert config.robot_config == str((tmp_path / "robot.json").resolve())


def test_json_src_path_is_relative_to_repository(tmp_path):
  relative = "src/omnik/ik_gen/examples/t1_bimanual_home.json"
  config = config_module.load_config(_config(tmp_path, relative))
  assert config.robot_config == str(config_module.REPOSITORY_ROOT / relative)


def test_other_json_paths_are_relative_to_config_directory(tmp_path, monkeypatch):
  path = _config(tmp_path, "robots/robot.json")
  caller = tmp_path / "caller"
  caller.mkdir()
  monkeypatch.chdir(caller)
  assert config_module.load_config(path).robot_config == str((tmp_path / "robots/robot.json").resolve())


def test_cli_robot_override_is_relative_to_caller_and_takes_precedence(tmp_path, monkeypatch):
  path = _config(tmp_path, "other.json")
  caller = tmp_path / "caller"
  caller.mkdir()
  monkeypatch.chdir(caller)
  config = config_module.load_config(path, {"robot_config": "chosen.json"})
  assert config.robot_config == str((caller / "chosen.json").resolve())


def test_cli_passes_resolved_json_robot_to_trainer(tmp_path, monkeypatch):
  entry = importlib.import_module("omnik.omni_ik.fk_policy.__main__")
  path = _config(tmp_path, "robot.json")
  called = {}
  runner = types.ModuleType("omnik.omni_ik.fk_policy.runner")

  def train(input_path, robot_config, run_dir, config, **kwargs):
    called.update(robot_config=robot_config, config=config)
    return {"checked": True}

  runner.train = train
  monkeypatch.setitem(sys.modules, runner.__name__, runner)
  monkeypatch.setattr(sys, "argv", ["fk_policy", "train", "--input", "data",
    "--run-dir", "run", "--config", str(path), "--dry-run"])
  entry.main()
  assert called["robot_config"] == str((tmp_path / "robot.json").resolve())
  assert called["config"].robot_config == called["robot_config"]


def test_cli_missing_robot_has_clear_error(tmp_path, monkeypatch, capsys):
  entry = importlib.import_module("omnik.omni_ik.fk_policy.__main__")
  path = _config(tmp_path)
  monkeypatch.setattr(sys, "argv", ["fk_policy", "train", "--input", "data",
    "--run-dir", "run", "--config", str(path)])
  with pytest.raises(SystemExit) as error:
    entry.main()
  assert error.value.code == 2
  assert "requires --robot-config or robot_config" in capsys.readouterr().err


@pytest.mark.parametrize("extra, expected_robot_count", [([], 0), (["legacy.json"], 1),
  (["legacy.json", "--robot-config", "override.json"], 2)])
def test_shell_uses_config_robot_and_preserves_override_order(tmp_path, extra, expected_robot_count):
  repository = Path(__file__).resolve().parents[4]
  script = repository / "script/train_fk_policy.sh"
  launcher = tmp_path / "capture.py"
  launcher.write_text(f"#!{sys.executable}\nimport json,os,sys\n"
    "print(json.dumps({'argv':sys.argv[1:],'cwd':os.getcwd()}))\n")
  launcher.chmod(0o755)
  environment = {key: value for key, value in os.environ.items()
    if key not in {"FK_GPUS", "FK_DEVICE", "FK_RUN_DIR"}}
  environment.update(FK_PYTHON=str(launcher), FK_CONFIG="custom.json")
  process = subprocess.run(["bash", str(script), "dataset", *extra], cwd=tmp_path,
    env=environment, check=True, capture_output=True, text=True)
  captured = json.loads(process.stdout)
  args = captured["argv"]
  assert args.count("--robot-config") == expected_robot_count
  assert args[args.index("--config") + 1] == "custom.json"
  assert captured["cwd"] == str(tmp_path.resolve())
  if expected_robot_count == 2:
    assert args[-2:] == ["--robot-config", "override.json"]
