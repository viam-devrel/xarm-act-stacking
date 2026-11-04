# act-policy

A generic Viam custom training script that trains an
[ACT](https://huggingface.co/docs/lerobot/act) policy from scratch on
demonstrations of any arm, gripper and cameras captured in a Viam sequence
dataset, and produces a model that the `viam-labs:vla:policy` service can run.
It works for any task: the instruction for each demonstration comes from a tag,
and the component names are arguments.

It is published with the **Robot policy** task type, so the models it trains
show up as robot policies in the registry.

It is a small fork of
[`viam-labs/smolvla-so101-training`](https://github.com/viam-labs/smolvla-so101-training)
at commit `dee67ad`. The fork's changes start after the first commit, so
`git diff` against that commit shows all of them.

## What it trains on

The script takes a Viam **sequence dataset**: recordings made with
`viam:capture-control`, one sequence per demonstration. Each sequence needs:

- **The arm's `JointPositions`**, in degrees. The model's state is the arm's
  joints, plus one for the gripper if there is one.
- **The gripper's `DoCommand`**, captured with
  `{"docommand_input": {"get": true}}`. The response needs a numeric value
  under the key `gripper_read_key` (default `position`); set `gripper_open` and
  `gripper_closed` to its value at each end. To train without a gripper, pass
  `gripper=` empty.
- **Each camera's `GetImages`**.

Pass your component names as the required `arm`, `gripper` and `cameras`
arguments (see [Arguments](#arguments)).

The instruction comes from a tag: `task:`, which is what the
[capture-control web app](https://github.com/viam-labs/capture-control-webapp)
writes, for example `task:stack the red block on the blue block`, or `cmd:`.
A dataset can mix the two.

Every sequence must be recorded at the same capture rate. The policy runs at
that rate, so it is also the rate its controller needs to use.

## What a job does

1. **Copies the images** from the organization's data storage to local disk,
   with the Cloud Storage transfer manager. This is much faster than reading
   them through the job's `/gcs` mount.
2. **Joins the gripper to the arm.** Each arm reading is matched with the
   nearest gripper reading, within `tolerance_s` (0.05 s by default). The
   gripper value is scaled to 0 = open, 1 = closed, and added after the arm's
   joints.
3. **Checks the capture rate** is the same in every sequence. A sequence more
   than 2% off the median, usually one whose first camera dropped frames, is
   left out with a warning and listed in `viam_training.json`; if more than 10%
   are off, the job stops, because the recording rate itself is inconsistent.
4. **Converts to a LeRobot dataset** with
   [`viam-sequence-to-lerobot`](https://github.com/viam-labs/viam-sequence-to-lerobot).
   The action is the next position, one episode is made per sequence, and the
   instruction comes from the `task:` tag, or the `cmd:` tag if there is no
   `task:` one. If `image_size` is set, images are downscaled during this step.
5. **Checks the dataset**: state and action have one value per joint, every
   camera is present, and the frame rate and episode count are right. The
   report lists each camera's feature key and shape.
6. **Trains an ACT policy from scratch** with `lerobot-train`, using the
   ResNet18 ImageNet backbone. The job stops if PyTorch cannot use a GPU.
7. **Writes the model**. This is the checkpoint, plus `viam_training.json` and
   `loss_curve.json`, which holds the loss at every logged step.

Every log line is plain `key=value` text tagged `act_policy`. A heartbeat
line every minute says which stage is running, so a quiet log means a stall.

## Running it

The script is `act-policy` in the Viam registry. Run it in the public
training container **LeRobot SmolVLA for SO-101 (0.1: NVIDIA driver env)**.
The container already has LeRobot, the converter and the base models
installed. It is reused because it pins the same LeRobot commit that
`viam-labs:vla` loads checkpoints with, so a model you train with it can be
deployed.

In the Viam app, train a model on your sequence dataset with **Custom**
training: choose `act-policy` as the script and that container from the
container list, then add any [arguments](#arguments).

With the CLI (version 1.12.0 or later), find the container's ID with
`viam train containers list --org-id=<org id>`, then submit:

```bash
viam train submit custom from-registry --dataset-id=<dataset id> --org-id=<org id> --model-name=<model name> --model-version=<new version> --script-name=<namespace>:act-policy --version=<script version> --container-id=<container id> --args=arm=xarm,gripper=xarm-gripper,gripper_read_key=pos,gripper_open=840,gripper_closed=2,cameras=scene-cam+wrist-cam
```

Viam splits `--args` on commas, so `cameras` uses `+` between names.

```bash
viam train logs --job-id=<job id>
```

Every `--model-version` must be new. To deploy the model, use the
`viam-labs:vla:policy` service, then pin the package's `version` to the one
you trained.

## Arguments

Pass these with `--args key=value,key=value`. A value that holds a list uses
`+` between its items.

| Argument | Default | What it sets |
| --- | --- | --- |
| `steps` | 50000 | Training steps. See Choosing the defaults |
| `batch_size` | 8 | Samples per step |
| `chunk_size` | 100 | Actions ACT predicts per call |
| `n_action_steps` | 0 | Actions the policy plays out per call, at most `chunk_size`. 0 means `chunk_size`. Saved in the model's `config.json`. `viam-labs:vla:controller` runs at most `min(actions_per_chunk, n_action_steps)` of each chunk, so keep this at or above the `actions_per_chunk` you deploy with |
| `save_freq` | 0 | Checkpoint every this many steps. 0 means `steps` / 3 |
| `log_freq` | 50 | `lerobot-train` logs a line every this many steps |
| `use_amp` | `true` | Mixed precision. On a GPU that supports bf16 it passes `--accelerator.mixed_precision=bf16`; `viam_training.json` records the precision actually used. Ignored on cpu and mps |
| `num_workers` | 12 | Data loader workers |
| `arm` | Required | The arm component |
| `gripper` | Required | The gripper component; pass an empty value (`gripper=`) for no gripper channel |
| `gripper_read_key` | `position` | The key in the gripper's `{"get": true}` response that holds its reading |
| `gripper_open`, `gripper_closed` | 100, 0 | The gripper's raw readings when open and closed |
| `cameras` | Required | Camera names, separated by `+` or spaces. The first sets the frame clock |
| `image_size` | 0 | Downscale images so the longest side is this many pixels. 0 keeps the camera's size. See Choosing the defaults |
| `tolerance_s` | 0.05 | How far apart in seconds an arm reading and its gripper reading can be |
| `task_prefix` | `task: cmd:` | The tag prefixes that mark the instruction, separated by spaces and tried in order |
| `clamp_joint` | none | `INDEX:MAX_DEGREES`, for example `3:95`, to clamp one joint |
| `lerobot_args` | none | Any other `lerobot-train` flag, separated by `+`. To change the learning rate, set both flags: `--policy.optimizer_lr=5e-5+--policy.optimizer_lr_backbone=5e-5`. Setting only the first leaves the backbone at 1e-5 |
| `device` | `cuda` | `cuda` in a Viam job; `mps` or `cpu` locally |
| `vcodec` | `auto` | Video codec. `auto` uses the first candidate that can encode on this machine |
| `stage` | `train` | `prepare` stops before training; `probe_io` only tests the GPU and image copy speed |

The I/O tuning arguments (`copy_images`, `copy_threads`, `copy_method`,
`probe_files`, `probe_tests`, `heartbeat_s`, `binary_root`, `work_dir`) are
not listed here. See `--help`.

### Example: xArm6 with its gripper

The xArm6 gripper reports `pos` from 2 (closed) to 840 (open), so override the
gripper defaults: `gripper_read_key=pos`, `gripper_open=840`,
`gripper_closed=2`.

### Example: SO-101

The defaults already fit the SO-101 gripper, so pass only `arm`, `gripper` and
`cameras`.

### Cameras

Keep camera resolution and settings the same between recording and
deployment. The controller's `image_fit: pad` scales each image to the trained
shape and keeps its aspect ratio, so a different aspect ratio adds black bars
that training never saw. The policy's camera feature keys are
`observation.images.<component>`, with hyphens in the component name turned
into underscores.

## Choosing the defaults

Measured on 2026-11-04, cloud job `6aeb7fa498a7b83c51560407`, script 0.0.2, in
the "LeRobot SmolVLA for SO-101 (0.1: NVIDIA driver env)" container:

- The GPU was an NVIDIA A100-SXM4-40GB. Mixed precision was bf16, chosen
  automatically.
- The dataset was SO-101, with 240 episodes, 85,175 frames at 20 fps, and two
  640x480 cameras.
- Training took a median of 0.081 s per step at batch 8, with `image_size` 0.
- Stage times:
  - The image copy took 567 s for 170,874 images (3.1 GB).
  - The video conversion took 1,220 s.
  - 200 training steps took 79 s.

The workshop dataset is about 50 episodes of about 20 s at 10 Hz, which is
about 10,000 frames. At 0.081 s per step, 50,000 steps take about 68 minutes of
training. Preparation should take about 5 minutes at that size, since copying
and conversion scale with the frame count.

- **`steps` is 50000.** That's about 40 passes over 10,000 frames at batch 8
  (1,250 steps per pass).
- **`batch_size` is 8.** That's ACT's standard. The A100 has room for more, but
  a larger batch would need its own timing run and a scaled learning rate.
- **`image_size` is 0**, the native size, because time per step isn't the
  bottleneck.

Recheck all of this on xArm data. The first xArm run's `median_step_s` and
stage times are the numbers to compare.

## Running it locally

Install it with `pip install .`, which installs LeRobot and the converter at
the pinned commits (the container uses Python 3.12), and have `ffmpeg` on your
`PATH`. `--device mps` or `--device cpu` then runs it on a sequence dataset
exported with `viam dataset export`:

```bash
python -m model.training --binary_data_file=<dir>/binary_data.parquet --tabular_data_file=<dir>/tabular_data.parquet --sequences_file=<dir>/sequences.parquet --model_output_directory=<out> --device=mps --steps=200
```

`viam training-script test-local` also works. The script accepts and ignores the `--dataset_file` argument it passes.

This is slow, so it is meant for checking a dataset, not for training a model.

## Publishing a new version

From `training/`:

```bash
tar -czf act-policy-<version>.tar.gz setup.py model
```

```bash
viam training-script upload --org-id=<org id> --path=act-policy-<version>.tar.gz --script-name=act-policy --version=<version> --framework=registry --type=robot_policy --module-resource=viam-labs:vla:policy --url=https://github.com/viam-devrel/xarm-act-stacking --visibility=<private|public>
```

Bump `version` in `setup.py` to match.

## License

Apache 2.0. See [LICENSE](../LICENSE).
