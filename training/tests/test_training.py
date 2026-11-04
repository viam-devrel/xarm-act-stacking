import json
from pathlib import Path

import pandas as pd
import pytest

from model import training as t

REQUIRED = ["--binary_data_file=b", "--tabular_data_file=t",
            "--sequences_file=s", "--model_output_directory=o",
            "--arm=a", "--gripper=g", "--cameras=c1+c2"]


def args(*extra):
    return t.parse_args(REQUIRED + list(extra))


def test_generic_defaults():
    a = args()
    assert a.gripper_read_key == "position"
    assert (a.gripper_open, a.gripper_closed) == (100.0, 0.0)
    assert a.task_prefix.split()[0] == "task:"
    assert (a.batch_size, a.chunk_size) == (8, 100)


@pytest.mark.parametrize("drop", ["--arm", "--gripper", "--cameras"])
def test_component_args_required(drop):
    full = REQUIRED
    with pytest.raises(SystemExit):
        t.parse_args([x for x in full if not x.startswith(drop + "=")])


def test_empty_gripper_means_no_channel():
    argv = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s",
            "--model_output_directory=o", "--arm=a", "--cameras=c1", "--gripper="]
    assert t.parse_args(argv).gripper == ""


def test_n_action_steps_zero_means_chunk_size():
    assert args().n_action_steps == 100
    assert args("--chunk_size=50").n_action_steps == 50
    assert args("--chunk_size=50", "--n_action_steps=20").n_action_steps == 20


def test_n_action_steps_above_chunk_size_exits():
    with pytest.raises(SystemExit):
        args("--chunk_size=50", "--n_action_steps=100")


def test_negative_image_size_exits():
    with pytest.raises(SystemExit):
        args("--image_size=-1")


def test_scheduler_args_are_gone():
    with pytest.raises(SystemExit):
        args("--warmup_steps=10")


def write_tabular(path, gripper_output):
    ts = pd.to_datetime([0, 100, 200], unit="ms")
    rows = []
    for i, ts_i in enumerate(ts):
        rows.append({"sequence_id": "s1", "timestamp": ts_i, "part_id": "p", "component_name": "xarm",
                     "method_name": "JointPositions",
                     "payload": json.dumps({"positions": {"values": [float(i)] * 6}})})
        rows.append({"sequence_id": "s1", "timestamp": ts_i, "part_id": "p", "component_name": "xarm-gripper",
                     "method_name": "DoCommand",
                     "payload": json.dumps({"docommand_output": gripper_output})})
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_fold_gripper_reads_position_by_default(tmp_path):
    tab = tmp_path / "tabular.parquet"
    write_tabular(tab, {"position": 100})
    a = t.parse_args(["--binary_data_file=b", f"--tabular_data_file={tab}",
                      "--sequences_file=s", "--model_output_directory=o",
                      "--arm=xarm", "--gripper=xarm-gripper", "--cameras=c1"])
    stats = t.fold_gripper(a, tmp_path, t.Progress())
    assert stats["state_dim"] == 7
    assert stats["gripper_min"] == 0.0  # 100 is fully open


def test_fold_gripper_custom_key(tmp_path):
    tab = tmp_path / "tabular.parquet"
    write_tabular(tab, {"pos": 2})
    a = t.parse_args(["--binary_data_file=b", f"--tabular_data_file={tab}", "--sequences_file=s",
                      "--model_output_directory=o", "--arm=xarm", "--gripper=xarm-gripper", "--cameras=c1", "--gripper_read_key=pos",
                      "--gripper_open=840", "--gripper_closed=2"])
    assert t.fold_gripper(a, tmp_path, t.Progress())["gripper_max"] == 1.0  # 2 is fully closed


def test_fold_gripper_missing_key_names_found_keys(tmp_path):
    tab = tmp_path / "tabular.parquet"
    write_tabular(tab, {"pos": 50})
    a = t.parse_args(["--binary_data_file=b", f"--tabular_data_file={tab}",
                      "--sequences_file=s", "--model_output_directory=o",
                      "--arm=xarm", "--gripper=xarm-gripper", "--cameras=c1"])
    with pytest.raises(SystemExit, match=r"position.*gripper_read_key"):
        t.fold_gripper(a, tmp_path, t.Progress())


def test_normalize_gripper_xarm_range():
    out = t.normalize_gripper(pd.Series([840.0, 2.0, 900.0, -5.0]).to_numpy(), 840.0, 2.0)
    assert list(out) == [0.0, 1.0, 0.0, 1.0]


def test_train_command_is_act():
    a = args("--steps=300", "--chunk_size=50", "--lerobot_args=--seed=7+--policy.optimizer_lr=5e-5")
    cmd = t.train_command(a, "lerobot-train", Path("/ds"), "local/xarm-dataset", Path("/out"), "bf16")
    assert cmd[0] == "lerobot-train"
    assert "--policy.type=act" in cmd
    assert not any("scheduler" in c or "use_amp" in c or "policy.path" in c for c in cmd)
    assert "--policy.chunk_size=50" in cmd and "--policy.n_action_steps=50" in cmd
    assert "--accelerator.mixed_precision=bf16" in cmd
    assert "--steps=300" in cmd and "--save_freq=100" in cmd
    assert cmd[-2:] == ["--seed=7", "--policy.optimizer_lr=5e-5"]


def test_train_command_omits_precision_flag_when_no():
    a = args()
    cmd = t.train_command(a, "lerobot-train", Path("/ds"), "local/xarm-dataset", Path("/out"), "no")
    assert not any(c.startswith("--accelerator.mixed_precision") for c in cmd)


def test_mixed_precision():
    gpu = {"bf16_supported": True}
    assert t.mixed_precision("true", "cuda", gpu) == "bf16"
    assert t.mixed_precision("false", "cuda", gpu) == "no"
    assert t.mixed_precision("true", "cuda", {"bf16_supported": False}) == "no"
    assert t.mixed_precision("true", "mps", gpu) == "no"


def test_cameras_normalized():
    assert args("--cameras='a b'").cameras == "a b"
    assert args("--cameras=a+b").cameras == "a b"
    assert args("--cameras=a  b").cameras == "a b"
    assert args('--cameras="a+b"').cameras == "a b"


def test_empty_cameras_exits():
    with pytest.raises(SystemExit):
        args("--cameras=''")


def test_measure_fps_unknown_clock_camera():
    df = pd.DataFrame({"sequence_id": ["s"] * 3,
                       "timestamp": pd.to_datetime([0, 50, 100], unit="ms"),
                       "component_name": "cam-a"})
    with pytest.raises(SystemExit, match="cam-a"):
        t.measure_fps(df, "'cam-a", t.Progress())
