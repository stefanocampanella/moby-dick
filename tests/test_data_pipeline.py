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
"""Tests of the Grain pipeline built from the training config (mobydick.data.pipeline), on the synthetic store
(`training_configs` and `reference` of conftest.py)."""

import multiprocessing
import os
import pathlib
import signal

import numpy as np
import pytest
import xarray as xr
from absl import flags

from mobydick.config import read_configs
from mobydick.data import pipeline, stores
from mobydick.data.grain_runtime import GrainRuntimeConfig
from mobydick.data.source import select_levels
from mobydick.training.config import TrainingConfig
from mobydick.xarray_utils import xarray_jax

PRODUCTION_CONFIG = pathlib.Path(__file__).parents[1] / "configs" / "training" / "production_run.toml"


def test_shipped_training_configs_are_valid():
  """The training configs validate and read the store bound by scripts/train.sh and a graph file of the geometry
  directory (which holds the grid mask: scripts/train.sh binds no mask)."""
  for path in PRODUCTION_CONFIG.parent.glob("*.toml"):
    configs = read_configs(path, schema=TrainingConfig)
    assert configs.dataset.path == "/data/dataset"
    assert configs.graph.path.startswith("/data/geometry/") and configs.graph.path.endswith(".nc")


@pytest.mark.parametrize("section", ["climatology", "anomaly_std"])
def test_statistics_of_the_old_dataloader_are_rejected(training_configs, section):
  """The raw-data statistics of the previous dataloader are no longer accepted in training configs."""
  with pytest.raises(ValueError, match=section):
    TrainingConfig.model_validate({**training_configs.model_dump(), section: {"path": "/data/" + section}})


def test_map_dataset_yields_inputs_targets_forcings(training_configs):
  """The pipeline built from the config yields batches of inputs, targets and forcings with the task's variables."""
  dataset = stores.get_dataset(training_configs)
  assert dataset["level"].values.tolist() == list(training_configs.task.levels)
  map_dataset = pipeline.get_map_dataset(training_configs, dataset, seed=0)
  sample = map_dataset[0]
  assert sample is not None
  inputs, targets, forcings = sample
  task = training_configs.task
  assert set(inputs.data_vars) == set(task.input_variables)
  assert set(targets.data_vars) == set(task.target_variables)
  assert set(forcings.data_vars) == set(task.forcing_variables)
  # One input day and one target day, as input_duration and target_lead_times in the config are "1D".
  assert inputs.sizes["time"] == 1 and targets.sizes["time"] == 1
  # Static inputs have no time dimension.
  assert "time" not in inputs["deptho"].dims and "time" not in inputs["lsm"].dims
  assert inputs["thetao"].sizes["level"] == len(training_configs.task.levels)
  assert inputs["thetao"].sizes["batch"] == training_configs.grain_dataset.local_batch_size
  assert len(map_dataset) > 0


@pytest.mark.parametrize(
  ("num_samples", "first_input_days"),
  [(3, ["2020-03-02", "2020-03-03", "2020-03-04"]), (2, ["2020-03-02", "2020-03-04"])],
)
def test_validation_windows_are_held_out_and_evenly_spaced(training_configs, reference, num_samples, first_input_days):
  """Validation windows start after split_date, spread evenly over the held-out days, and are the same every time."""
  configs = TrainingConfig.model_validate({**training_configs.model_dump(), "validation": {"num_samples": num_samples}})
  dataset = stores.get_dataset(configs)
  validation = pipeline.get_validation_dataset(configs, dataset)
  assert len(validation) == num_samples
  for day, sample, again in zip(
    first_input_days, validation, pipeline.get_validation_dataset(configs, dataset), strict=True
  ):
    for a, b in zip(sample, again, strict=True):
      xr.testing.assert_identical(a, b)
    inputs, targets, _ = sample
    assert set(targets.data_vars) == set(configs.task.target_variables)
    # The input day of the window is the expected held-out day.
    expected = select_levels(reference, list(configs.task.levels))["thetao"].sel(time=day)
    np.testing.assert_allclose(inputs["thetao"].isel(batch=0, time=0).values, expected.values)


def test_validation_needs_enough_held_out_windows(training_configs):
  """More validation windows than the held-out period has are an error, as is a missing [validation] section."""
  dataset = stores.get_dataset(training_configs)
  without = TrainingConfig.model_validate({**training_configs.model_dump(), "validation": None})
  with pytest.raises(ValueError, match="No \\[validation\\]"):
    pipeline.get_validation_dataset(without, dataset)
  configs = TrainingConfig.model_validate({**training_configs.model_dump(), "validation": {"num_samples": 4}})
  with pytest.raises(ValueError, match="held-out period has 3"):
    pipeline.get_validation_dataset(configs, dataset)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_stream_with_grain_workers(training_configs, num_workers):
  """Grain workers get the pickled pipeline and reopen the store; batches match those read in this process."""
  # Grain reads absl flags, which the moby-dick CLI marks as parsed.
  flags.FLAGS.mark_as_parsed()
  dataset = stores.get_dataset(training_configs)
  grain_runtime = GrainRuntimeConfig(num_workers=num_workers, num_threads=1, prefetch_buffer_size=1)
  stream = pipeline.get_dataset_stream(training_configs, dataset, seed=0, grain_runtime=grain_runtime)
  iterator = iter(stream.dataset)
  expected = pipeline.get_map_dataset(training_configs, dataset, seed=0)
  for step in range(2):
    sample = expected[step]
    assert sample is not None
    for streamed, read in zip(next(iterator), sample, strict=True):
      # Batches from workers hold shared-memory arrays, which xarray operations reject: compare copies.
      assert set(streamed.data_vars) == set(read.data_vars)
      for name, values in read.data_vars.items():
        np.testing.assert_allclose(np.array(xarray_jax.unwrap(streamed[name].data)), values.values, err_msg=name)


def test_grain_workers_survive_sigterm(training_configs):
  """Grain workers ignore SIGTERM, which a scheduler sends to all processes before a time limit, and still stop when
  the iterator is closed."""
  flags.FLAGS.mark_as_parsed()
  dataset = stores.get_dataset(training_configs)
  grain_runtime = GrainRuntimeConfig(num_workers=1, num_threads=1, prefetch_buffer_size=1)
  stream = pipeline.get_dataset_stream(training_configs, dataset, seed=0, grain_runtime=grain_runtime)
  others = set(multiprocessing.active_children())
  iterator = iter(stream.dataset)
  next(iterator)
  workers = [child for child in multiprocessing.active_children() if child not in others]
  assert workers
  for worker in workers:
    assert worker.pid is not None
    os.kill(worker.pid, signal.SIGTERM)
  for _ in range(2):
    next(iterator)
  assert all(worker.is_alive() for worker in workers)
  iterator.close()
  for worker in workers:
    worker.join(timeout=30)
    assert not worker.is_alive()
