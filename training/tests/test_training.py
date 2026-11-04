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
