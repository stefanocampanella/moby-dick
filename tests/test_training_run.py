# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS-IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""End-to-end training on CPU: moby-dick train on the synthetic standardized store, a tiny model on the icosahedral
multi-mesh, 4 devices in one process, then a restart with --continue.

Training initializes jax.distributed, which must happen before any other JAX call: each run is a subprocess with a
one-process "cluster" on localhost.
"""

import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
from typing import Any

import haiku as hk
import jax
import numpy as np
import pytest
import xarray as xr
from click.testing import CliRunner

from mobydick.cli import cli
from mobydick.config import read_configs
from mobydick.data import pipeline
from mobydick.data.commands import compute_scales, make_training_store
from mobydick.data.source import open_store
from mobydick.geometry.grid import get_grid
from mobydick.graphs import icosahedral, model_graphs
from mobydick.graphs.graph_store import read_graph_store, write_graph_store
from mobydick.predictors import autoregressive
from mobydick.training.config import TrainingConfig
from mobydick.training.inputs import read_inputs
from mobydick.training.predictor import get_predictor
from mobydick.training.saved_model import load_model
from mobydick.xarray_utils import xarray_jax

REPOSITORY = pathlib.Path(__file__).parents[1]
PRODUCTION_CONFIG = REPOSITORY / "configs" / "training" / "production_run.toml"
TRAINING_STEPS = 4
INPUT_VARIABLES = '["thetao", "zos", "deptho", "seafrac", "lsm", "year_progress_sin", "year_progress_cos"]'

# Runs moby-dick train in a fresh process: jax.distributed with one process on localhost, then the CLI (its own call
# to jax.distributed.initialize, which needs a cluster to detect, is skipped), through the moby-dick group.
RUNNER = """
import socket
import sys

import jax

with socket.socket() as s:
  s.bind(("127.0.0.1", 0))
  port = s.getsockname()[1]
jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=1, process_id=0)
jax.distributed.initialize = lambda *args, **kwargs: None

from mobydick.cli import cli

cli.main(sys.argv[1:], prog_name="moby-dick")
"""

# The same with several processes: the port, their number and the index of this one come first.
MULTIPROCESS_RUNNER = """
import sys

import jax

port, num_processes, process_id = map(int, sys.argv[1:4])
jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=num_processes, process_id=process_id)
jax.distributed.initialize = lambda *args, **kwargs: None

from mobydick.cli import cli

cli.main(sys.argv[4:], prog_name="moby-dick")
"""


def _set(text: str, pattern: str, replacement: str) -> str:
  text, count = re.subn(pattern, replacement, text, flags=re.MULTILINE | re.DOTALL)
  assert count == 1, pattern
  return text


@pytest.fixture(scope="module")
def setup(training_store_path, scales_path, mask_path, tmp_path_factory) -> dict[str, Any]:
  """The tiny training config, its inputs in a data directory at the paths of the shipped configs (synthetic store,
  its scales, a graph store of the icosahedral mesh on the grid of the synthetic mask), and the output paths."""
  root = tmp_path_factory.mktemp("training")
  data = root / "data"
  (data / "geometry").mkdir(parents=True)
  (data / "dataset").symlink_to(training_store_path)
  (data / "scales").symlink_to(scales_path)
  graph = data / "geometry" / "mesh.zarr"
  write_graph_store(graph, model_graphs.build([icosahedral.get_multi_mesh_data(1)], get_grid(mask_path), 0.6, 1.5))

  text = PRODUCTION_CONFIG.read_text()
  for pattern, replacement in (
    (r"^training_steps = [\d_]+", "training_steps = STEPS"),
    (r"^autoregressive_steps = .*?$", "autoregressive_steps = 1"),
    (r"^best_metric = .*?$", 'best_metric = "valid_loss"'),
    (r"^input_variables = \[.*?\]", f"input_variables = {INPUT_VARIABLES}"),
    (r"^target_variables = \[.*?\]", 'target_variables = ["thetao", "zos"]'),
    (
      r"^forcing_variables = \[.*?\]",
      'forcing_variables = ["ssrd", "tp", "tp_wet", "year_progress_sin", "year_progress_cos"]',
    ),
    (r"^latent_size = \d+", "latent_size = 8"),
    (r"^edge_latent_size = \d+", "edge_latent_size = 4"),
    (r"^gnn_msg_steps = .*?$", "gnn_msg_steps = 2"),
    (
      r"^\[model.per_variable_weights\].*?(?=^# Graph store)",
      "[model.per_variable_weights]\nzos = 0.5\nthetao = 1.0\n\n",
    ),
    (r"^path = \"geometry/.*?$", 'path = "geometry/mesh.zarr"'),
    (r"^io_threads = \d+", "io_threads = 2"),
    (r"^train_end = .*?$", "train_end = 2020-02-27"),
    (r"^local_batch_size = \d+", "local_batch_size = 4"),
    (r"^warmup_steps = [\d_]+", "warmup_steps = 1"),
    (r"^decay_steps = [\d_]+", "decay_steps = 10"),
    (r"^save_interval_steps = [\d_]+", "save_interval_steps = 2"),
    (r"(?<=^\[validation\]\n)interval_steps = \d+\nnum_samples = \d+", "interval_steps = 2\nnum_samples = 4"),
    (
      r"(?<=^\[validation.rollout\]\n)steps = \d+\ninterval_steps = \d+\nnum_samples = \d+",
      "steps = 2\ninterval_steps = 2\nnum_samples = 4",
    ),
  ):
    text = _set(text, pattern, replacement)
  configs = {}
  for steps in (TRAINING_STEPS // 2, TRAINING_STEPS):
    configs[steps] = root / f"tiny_{steps}.toml"
    configs[steps].write_text(text.replace("training_steps = STEPS", f"training_steps = {steps}"))
  return {
    "configs": configs,
    "data": data,
    "mask": mask_path,
    "model": root / "model",
    "train": root / "train",
    "tensorboard": root / "tb",
  }


def _train(config: pathlib.Path, setup: dict, *options: str) -> subprocess.CompletedProcess:
  env = {
    **os.environ,
    "PYTHONPATH": str(REPOSITORY / "src"),
    "MOBYDICK_NO_BANNER": "1",
    "JAX_PLATFORMS": "cpu",
    # No Grain worker processes: windows are read in the training process.
    "MOBYDICK_GRAIN_NUM_WORKERS": "0",
  }
  arguments = [
    "--data-dir",
    str(setup["data"]),
    "train",
    str(config),
    str(setup["model"]),
    str(setup["train"]),
    "--tensorboard-logdir",
    str(setup["tensorboard"]),
    "--log-level",
    "info",
    *options,
  ]
  return subprocess.run(
    [sys.executable, "-c", RUNNER, *arguments], env=env, capture_output=True, text=True, check=False, timeout=900
  )


def test_train_and_continue(setup):
  """Training runs its steps (batch split over 4 devices, validation, checkpoints, TensorBoard) and saves the best
  model; a second run with --continue and more steps resumes after the last checkpoint and finishes the steps."""
  first = _train(setup["configs"][TRAINING_STEPS // 2], setup)
  assert first.returncode == 0, first.stderr[-5000:]
  log = first.stderr
  assert "Using a JAX mesh with 4 devices" in log
  assert "outside the mask" not in log  # The graph store has the mask of the data.
  assert len(re.findall(r"Step \d+ timings", log)) == TRAINING_STEPS // 2
  losses = [float(loss) for loss in re.findall(r"Step \d+ validation: loss ([\d.]+)", log)]
  assert len(losses) == 1 and np.isfinite(losses).all()
  rollouts = re.findall(r"rollouts: loss ([\d.]+), first step ([\d.]+), last step ([\d.]+)", log)
  assert len(rollouts) == 1 and np.isfinite([float(loss) for loss in rollouts[0]]).all()
  assert "gradient clipped" not in log  # The limit of the shipped settings is a safeguard.
  assert setup["model"].exists()
  assert any(setup["tensorboard"].rglob("events.out.tfevents.*"))

  second = _train(setup["configs"][TRAINING_STEPS], setup, "--continue", "--overwrite")
  assert second.returncode == 0, second.stderr[-5000:]
  log = second.stderr
  assert f"starting at step {TRAINING_STEPS // 2}" in log
  steps = [int(step) for step in re.findall(r"Step (\d+) timings", log)]
  assert steps == list(range(TRAINING_STEPS // 2, TRAINING_STEPS))
  # The settings are compared with those of the run continued: a forgotten --set must not go unnoticed.
  changes = re.findall(r"Continuing with other settings than the run before: (.*)", log)
  assert changes == [f"training_steps: {TRAINING_STEPS // 2} -> {TRAINING_STEPS}"]

  model = load_model(setup["model"])
  assert model.settings.task.target_variables == ("thetao", "zos")
  levels = model.settings.task.resolved_levels
  assert levels == tuple(range(len(levels))) != ()  # The store's, resolved.
  assert model.settings.model.latent_size == 8
  assert model.settings.model.edge_latent_size == 4
  assert model.params


def test_evaluate(setup, tmp_path):
  """moby-dick evaluate on the model trained above: the errors of persistence equal those computed directly from the
  store, on the target days of the validation windows (so each error is on its own day and level); the model has errors of
  the same order; other settings than those of its training are refused."""
  if not setup["model"].exists():
    assert _train(setup["configs"][TRAINING_STEPS], setup).returncode == 0
  output = tmp_path / "errors"
  arguments = ["--data-dir", str(setup["data"]), "evaluate", str(setup["configs"][TRAINING_STEPS]), str(setup["model"])]
  result = CliRunner().invoke(cli, [*arguments, str(output), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  assert "persistence" in result.output
  errors = xr.open_zarr(output)
  assert set(errors.data_vars) == {"thetao", "zos"} and errors["zos"].dims == ("time", "forecast")
  assert errors["time"].values.min() > np.datetime64("2020-02-29") and errors.sizes["time"] == 4

  store = open_store(str(setup["data"] / "dataset"), 1).load()
  decoded = read_graph_store(setup["data"] / "geometry" / "mesh.zarr").decoded_grid_mask()
  weights = (store["areacello"] * store["seafrac"]).astype(np.float64) * xr.DataArray(decoded, dims=("lat", "lon"))
  days = errors["time"].values
  for name, area in (("thetao", weights), ("zos", weights.isel(depth=0, drop=True))):
    change = store[name].sel(time=days).values - store[name].sel(time=days - np.timedelta64(1, "D")).values
    squares = xr.DataArray(change.astype(np.float64) ** 2, dims=store[name].dims)
    expected = (squares * area).sum(["lat", "lon"]) / area.sum(["lat", "lon"])
    ours = errors[name].sel(forecast="persistence")
    np.testing.assert_allclose(ours.values, expected.transpose(*ours.dims).values, rtol=1e-4)
    model = errors[name].sel(forecast="model").values
    assert np.isfinite(model).all() and (model < 100 * ours.values.max()).all()

  result = CliRunner().invoke(cli, [*arguments, str(output), "--set", "policy.bfloat16=false", "--overwrite"])
  assert result.exit_code != 0 and "bfloat16" in str(result.exception)
  other = setup["data"] / "geometry" / "other.zarr"
  write_graph_store(other, model_graphs.build([icosahedral.get_multi_mesh_data(2)], get_grid(setup["mask"]), 0.6, 1.5))
  result = CliRunner().invoke(cli, [*arguments, str(output), "--set", "graph.path=geometry/other.zarr", "--overwrite"])
  assert result.exit_code != 0 and "graph" in str(result.exception)
  result = CliRunner().invoke(cli, [*arguments, str(setup["model"]), "--overwrite"])
  assert result.exit_code != 0 and setup["model"].exists()


def test_inputs_given_as_changes_need_their_scales(setup, tmp_path, monkeypatch):
  """With input_differences every input that is normalized needs the scale of its changes: with residual scales that lack
  one, it would reach the model as states, unnoticed. Without input_differences only the targets need them."""
  monkeypatch.setenv("MOBYDICK_DATA_DIR", str(setup["data"]))
  xr.open_zarr(setup["data"] / "scales").drop_vars("ssrd").to_zarr(tmp_path / "scales")
  configs = read_configs(setup["configs"][TRAINING_STEPS], schema=TrainingConfig)
  task = configs.task.model_copy(update={"input_variables": (*configs.task.input_variables, "ssrd", "tp")})

  def read(differences):
    update = {"input_differences": differences, "residual_scales": str(tmp_path / "scales")}
    normalization = configs.normalization.model_copy(update=update)
    return read_inputs(configs.model_copy(update={"task": task, "normalization": normalization}))

  assert "ssrd" not in read(False).scales.diff_std
  with pytest.raises(ValueError, match="ssrd"):
    read(True)


@pytest.mark.parametrize("differences", [False, True])
def test_rollouts_chain_the_predictions(setup, monkeypatch, differences):
  """The losses of a rollout of the whole predictor (masks, residuals, normalization, bfloat16, Leviathan) equal those of
  one-step forecasts, each started by hand from the prediction of the one before, with parameters made for one step. So
  do they with two input days, the atmosphere among the inputs and all given as daily changes: each step takes its last
  day, of the ocean and of the atmosphere, from the step before."""
  monkeypatch.setenv("MOBYDICK_DATA_DIR", str(setup["data"]))
  configs = read_configs(setup["configs"][TRAINING_STEPS], schema=TrainingConfig)
  if differences:
    variables = (*configs.task.input_variables, "ssrd", "tp", "tp_wet")
    task = configs.task.model_copy(update={"input_variables": variables, "input_duration": "2D"})
    normalization = configs.normalization.model_copy(update={"input_differences": True})
    configs = configs.model_copy(update={"task": task, "normalization": normalization})
  graphs, dataset, task, scales, loss_masks, sea_area, sea_masks = read_inputs(configs)
  sections: dict[str, Any] = {
    "task": configs.task,
    "store": configs.dataset,
    "grain_dataset": configs.grain_dataset.model_copy(update={"local_batch_size": 2}),
    "dataset": dataset,
  }

  def predictor():
    return get_predictor(
      configs, task, graphs, scales.mean, scales.std, loss_masks, scales.diff_std, sea_area, sea_masks
    )

  one_step = hk.without_apply_rng(hk.transform(lambda *data: predictor().loss_and_predictions(*data)))
  rollout = hk.without_apply_rng(hk.transform(lambda *data: autoregressive.Predictor(predictor()).loss_per_step(*data)))
  params = one_step.init(jax.random.key(0), *xarray_jax.device_put(pipeline.get_init_sample(**sections)))
  inputs, targets, forcings = xarray_jax.device_put(
    pipeline.get_validation_dataset(**sections, num_samples=2, steps=3)[0]
  )
  loss, diagnostics = jax.jit(rollout.apply)(params, inputs, targets, forcings)
  assert loss.sizes == {"batch": 2, "time": 3}

  state = inputs
  apply = jax.jit(one_step.apply)
  for step in range(3):
    target, forcing = (
      values.isel(time=[step]).assign_coords(time=targets["time"].values[:1]) for values in (targets, forcings)
    )
    (expected, terms), prediction = apply(params, state, target, forcing)
    np.testing.assert_allclose(loss.isel(time=step).data, expected.data, rtol=1e-2)
    np.testing.assert_allclose(diagnostics["zos"].isel(time=step).data, terms["zos"].data, rtol=1e-2)
    following = {**prediction.data_vars, **forcing.data_vars}
    state = state.assign(
      {
        name: xr.concat([values.isel(time=slice(1, None)), following[name].transpose(*values.dims)], dim="time")
        .assign_coords(time=inputs["time"].values)
        .transpose(*values.dims)
        for name, values in state.items()
        if "time" in values.dims
      }
    )


@pytest.mark.parametrize("gradient_parts", [1, 2])
def test_train_on_two_steps(setup, tmp_path, gradient_parts):
  """Training on two steps, each from the prediction of the one before, runs through the same loop with the parameters of
  a one-step model, and the final model can be chosen by its rollouts. With a limit below any gradient's norm, the log has
  each step whose gradient is clipped, with its norm. Also with the gradients computed by parts."""
  outputs = {"data": setup["data"], **{name: tmp_path / name for name in ("model", "train", "tensorboard")}}
  options = ["--set", "autoregressive_steps=2", "--set", "checkpoints.best_metric=rollout_loss"]
  clipped = '[{name = "clip_by_global_norm", max_norm = 1.0e-9}, {name = "adamw", weight_decay = 0.1}]'
  options += ["--set", f"optimizer.gradient_transformation={clipped}"]
  options += ["--set", f"policy.gradient_parts={gradient_parts}"]
  run = _train(setup["configs"][TRAINING_STEPS], outputs, *options)
  assert run.returncode == 0, run.stderr[-5000:]
  norms = [float(norm) for norm in re.findall(r"Step \d+ gradient clipped: norm (\S+), limit 1e-09", run.stderr)]
  assert len(norms) == TRAINING_STEPS and np.isfinite(norms).all()
  rollouts = [float(loss) for loss in re.findall(r"Step \d+ rollouts: loss ([\d.]+)", run.stderr)]
  assert len(rollouts) == TRAINING_STEPS // 2 and np.isfinite(rollouts).all()
  best = int(re.findall(r"final model from step (\d+)", run.stderr)[0])
  assert best == 2 * int(np.argmin(rollouts)) + 1
  assert load_model(outputs["model"]).params


def test_processes_that_share_windows_train_as_half_as_many(setup, tmp_path):
  """Four processes of one device each, in pairs that share windows, each with half of the ocean, train as two with a window
  each: the same windows, and the same training, validation and rollout losses."""

  def losses(num_processes: int, devices_per_window: int) -> list[float]:
    root = tmp_path / str(num_processes)
    root.mkdir()
    with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      port = s.getsockname()[1]
    options = ["--set", "autoregressive_steps=2", "--set", f"policy.devices_per_window={devices_per_window}"]
    options += ["--set", "policy.bfloat16=false", "--set", "policy.compress_step_inputs=false"]
    options += ["--set", "checkpoints.best_metric=rollout_loss", "--set", "grain_dataset.local_batch_size=1"]
    command = [
      *("--data-dir", str(setup["data"]), "train", str(setup["configs"][TRAINING_STEPS // 2])),
      *(str(root / "model"), str(root / "train"), "--tensorboard-logdir", str(root / "tb"), "--log-level", "info"),
      *options,
    ]
    env = {
      **os.environ,
      "PYTHONPATH": str(REPOSITORY / "src"),
      "MOBYDICK_NO_BANNER": "1",
      "JAX_PLATFORMS": "cpu",
      "MOBYDICK_GRAIN_NUM_WORKERS": "0",
      "XLA_FLAGS": "--xla_force_host_platform_device_count=1",
    }
    logs = [(root / f"{index}.log").open("w+") for index in range(num_processes)]
    processes = [
      subprocess.Popen(
        [sys.executable, "-c", MULTIPROCESS_RUNNER, str(port), str(num_processes), str(index), *command],
        env=env,
        stdout=log,
        stderr=log,
      )
      for index, log in enumerate(logs)
    ]
    try:
      codes = [process.wait(timeout=900) for process in processes]
    finally:
      for process in processes:
        process.kill()
    texts = []
    for log in logs:
      log.seek(0)
      texts.append(log.read())
      log.close()
    assert codes == [0] * num_processes, "\n".join(text[-3000:] for text in texts)
    return [float(x) for x in re.findall(r"Step \d+ (?:validation|rollouts): loss ([\d.]+)", texts[0])]

  expected = losses(2, 1)
  assert len(expected) == 2
  np.testing.assert_allclose(losses(4, 2), expected, atol=2e-5)


def test_curriculum(setup, tmp_path):
  """The number of autoregressive steps grows during a run, and a run stopped where it changes and continued gives the same
  losses as the whole one: the number comes from the training step, and the new windows start from their beginning."""
  outputs = {"data": setup["data"], **{name: tmp_path / name for name in ("model", "train", "tensorboard")}}
  options = ["--set", "autoregressive_steps={first_step = 1, every = 1, up_to = 3}"]
  options += ["--set", "checkpoints.best_metric=rollout_loss"]
  # Changes between the input states, which each step takes from the last predictions, and of the forcings, which are
  # inputs too.
  variables = INPUT_VARIABLES.replace("]", ', "ssrd", "tp", "tp_wet"]')
  options += ["--set", f"task.input_variables={variables}"]
  losses = r"Step 3 (?:validation|rollouts): loss ([\d.]+)"
  whole = _train(setup["configs"][TRAINING_STEPS], outputs, *options)
  assert whole.returncode == 0, whole.stderr[-5000:]
  assert re.findall(r"Training on (\d) autoregressive steps", whole.stderr) == ["1", "2", "3"]

  shutil.rmtree(outputs["train"] / "3")  # As if stopped after step 1, the last one on 2 autoregressive steps.
  resumed = _train(setup["configs"][TRAINING_STEPS], outputs, *options, "--continue", "--overwrite")
  assert resumed.returncode == 0, resumed.stderr[-5000:]
  assert re.findall(r"Training on (\d) autoregressive steps", resumed.stderr) == ["3"]
  assert re.findall(r"Step (\d+) timings", resumed.stderr) == ["2", "3"]
  assert re.findall(losses, resumed.stderr) == re.findall(losses, whole.stderr) != []


def test_a_curriculum_fails_at_the_start_if_its_windows_do_not_exist(setup, tmp_path):
  """Windows of several steps that cannot be read (here steps of two days after two daily inputs) stop the run before its
  first step, not after all the training on one step."""
  outputs = {"data": setup["data"], **{name: tmp_path / name for name in ("model", "train", "tensorboard")}}
  options = ["--set", "autoregressive_steps={first_step = 1, every = 1, up_to = 3}"]
  options += ["--set", "grain_dataset.target_lead_times=2D", "--set", "checkpoints.best_metric=rollout_loss"]
  # Rollouts of one step on few windows, so that validation, whose windows are made first, does not stop the run itself.
  options += ["--set", "validation.rollout.steps=1", "--set", "grain_dataset.local_batch_size=1"]
  options += ["--set", "validation.num_samples=1", "--set", "validation.rollout.num_samples=1"]
  run = _train(setup["configs"][TRAINING_STEPS], outputs, *options)
  assert run.returncode != 0 and "cannot follow inputs of more than one time" in run.stderr
  assert "Step 0 timings" not in run.stderr


def test_train_on_raw_fields_in_float32(
  setup, local_copy_path, climatology_path, store_settings, write_config, tmp_path
):
  """The same settings train a model on raw fields, with only the store, its scales, the precision and the compression of
  two variables changed from the command line, and the residual scales of the anomalies, so that the two losses measure the same errors."""
  data = tmp_path / "data"
  data.mkdir()
  for name, target in (("geometry", "geometry"), ("anomaly_scales", "scales")):
    (data / name).symlink_to((setup["data"] / target).resolve())
  store = str(data / "dataset")
  arguments = [local_copy_path, climatology_path, store, "--config", str(write_config(store_settings))]
  for command, options in (
    (make_training_store, [*arguments, "--set", "anomalies=[]"]),
    (compute_scales, [store, str(data / "scales")]),
  ):
    result = CliRunner().invoke(command, [*options, "--log-level", "warning"])
    assert result.exit_code == 0, result.output
  outputs = {"data": data, **{name: tmp_path / name for name in ("model", "train", "tensorboard")}}
  options = ["--set", "policy.bfloat16=false", "--set", "normalization.residual_scales=anomaly_scales"]
  run = _train(setup["configs"][TRAINING_STEPS // 2], outputs, *options)
  assert run.returncode == 0, run.stderr[-5000:]
  losses = [float(loss) for loss in re.findall(r"Step \d+ validation: loss ([\d.]+)", run.stderr)]
  assert len(losses) == 1 and np.isfinite(losses).all()
  model = load_model(outputs["model"])
  assert all(values.dtype == np.float32 for module in model.params.values() for values in module.values())
  # What is needed to use the model: its predictions are changes over the residual scales, not over those of its store.
  assert not model.settings.bfloat16
  used, inputs, anomalies = (
    model.settings.scales,
    open_store(str(data / "scales"), 1),
    open_store(str(data / "anomaly_scales"), 1),
  )
  assert used["diff_std"]["zos"] == float(anomalies["zos"].sel(statistic="diff_std"))
  assert (
    used["mean"]["zos"] == float(inputs["zos"].sel(statistic="mean")) != float(anomalies["zos"].sel(statistic="mean"))
  )
