import json
from pathlib import Path

import pandas as pd
import pytest

from model import training as t

REQUIRED = ["--binary_data_file=b", "--tabular_data_file=t",
            "--sequences_file=s", "--model_output_directory=o"]


def args(*extra):
    return t.parse_args(REQUIRED + list(extra))


def test_xarm_defaults():
    a = args()
    assert (a.arm, a.gripper, a.gripper_read_key) == ("xarm", "xarm-gripper", "pos")
    assert (a.gripper_open, a.gripper_closed) == (840.0, 2.0)
    assert a.cameras == "scene-cam wrist-cam"
    assert a.task_prefix.split()[0] == "task:"
    assert (a.batch_size, a.chunk_size) == (8, 100)


def test_n_action_steps_zero_means_chunk_size():
    assert args().n_action_steps == 100
    assert args("--chunk_size=50").n_action_steps == 50
    assert args("--chunk_size=50", "--n_action_steps=20").n_action_steps == 20


def test_n_action_steps_above_chunk_size_exits():
    with pytest.raises(SystemExit):
        args("--chunk_size=50", "--n_action_steps=100")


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


def test_fold_gripper_reads_pos_by_default(tmp_path):
    tab = tmp_path / "tabular.parquet"
    write_tabular(tab, {"pos": 840})
    a = t.parse_args(["--binary_data_file=b", f"--tabular_data_file={tab}",
                      "--sequences_file=s", "--model_output_directory=o"])
    stats = t.fold_gripper(a, tmp_path, t.Progress())
    assert stats["state_dim"] == 7
    assert stats["gripper_min"] == 0.0  # 840 is fully open


def test_fold_gripper_custom_key(tmp_path):
    tab = tmp_path / "tabular.parquet"
    write_tabular(tab, {"position": 0})
    a = t.parse_args(["--binary_data_file=b", f"--tabular_data_file={tab}", "--sequences_file=s",
                      "--model_output_directory=o", "--gripper_read_key=position",
                      "--gripper_open=100", "--gripper_closed=0"])
    assert t.fold_gripper(a, tmp_path, t.Progress())["gripper_max"] == 1.0  # 0 is fully closed


def test_fold_gripper_missing_key_names_found_keys(tmp_path):
    tab = tmp_path / "tabular.parquet"
    write_tabular(tab, {"position": 50})
    a = t.parse_args(["--binary_data_file=b", f"--tabular_data_file={tab}",
                      "--sequences_file=s", "--model_output_directory=o"])
    with pytest.raises(SystemExit, match=r"position.*gripper_read_key"):
        t.fold_gripper(a, tmp_path, t.Progress())


def test_normalize_gripper_xarm_range():
    out = t.normalize_gripper(pd.Series([840.0, 2.0, 900.0, -5.0]).to_numpy(), 840.0, 2.0)
    assert list(out) == [0.0, 1.0, 0.0, 1.0]
