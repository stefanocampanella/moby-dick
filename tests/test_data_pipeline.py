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

import datetime
import multiprocessing
import os
import signal

import numpy as np
import pytest
import xarray as xr
from absl import flags

from mobydick.data import pipeline, stores
from mobydick.data.grain_runtime import GrainRuntimeConfig
from mobydick.data.source import select_levels
from mobydick.xarray_utils import xarray_jax


def _sections(configs, dataset) -> dict:
  """The settings sections, with one input day, and the opened store the pipeline functions take."""
  task = configs.task.model_copy(update={"input_duration": "1D"})
  return {"task": task, "store": configs.dataset, "grain_dataset": configs.grain_dataset, "dataset": dataset}


def test_map_dataset_yields_inputs_targets_forcings(training_configs):
  """The pipeline built from the config yields batches of inputs, targets and forcings with the task's variables."""
  dataset = stores.get_dataset(training_configs.dataset, training_configs.task.levels)
  assert dataset["level"].values.tolist() == list(training_configs.task.levels)
  map_dataset = pipeline.get_map_dataset(**_sections(training_configs, dataset), seed=0)
  sample = map_dataset[0]
  assert sample is not None
  inputs, targets, forcings = sample
  task = training_configs.task
  assert set(inputs.data_vars) == set(task.input_variables)
  assert set(targets.data_vars) == set(task.target_variables)
  assert set(forcings.data_vars) == set(task.forcing_variables)
  # One input day and one target day: input_duration and target_lead_times are "1D".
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
  """Validation windows start after train_end, spread evenly over the validation days, and are the same every time."""
  configs = training_configs
  dataset = stores.get_dataset(configs.dataset, configs.task.levels)
  validation = pipeline.get_validation_dataset(**_sections(configs, dataset), num_samples=num_samples)
  assert len(validation) == num_samples
  again = pipeline.get_validation_dataset(**_sections(configs, dataset), num_samples=num_samples)
  for day, sample, same in zip(first_input_days, validation, again, strict=True):
    for a, b in zip(sample, same, strict=True):
      xr.testing.assert_identical(a, b)
    inputs, targets, _ = sample
    assert set(targets.data_vars) == set(configs.task.target_variables)
    # The input day of the window is the expected held-out day.
    expected = select_levels(reference, list(configs.task.levels))["thetao"].sel(time=day)
    np.testing.assert_allclose(inputs["thetao"].isel(batch=0, time=0).values, expected.values, atol=2e-6)


def test_validation_needs_enough_windows(training_configs):
  """More validation windows than the validation period has are an error, not fewer windows than asked for."""
  dataset = stores.get_dataset(training_configs.dataset, training_configs.task.levels)
  with pytest.raises(ValueError, match="validation period has 3"):
    pipeline.get_validation_dataset(**_sections(training_configs, dataset), num_samples=4)


def test_validation_ends_before_the_test_period(training_configs, reference):
  """With validation_end, no validation window reaches the test days after it: two windows (inputs on 2020-03-02 and
  03-03, targets up to 03-04), not the third, whose target is on 03-05."""
  grain_dataset = training_configs.grain_dataset.model_copy(update={"validation_end": datetime.date(2020, 3, 4)})
  configs = training_configs.model_copy(update={"grain_dataset": grain_dataset})
  dataset = stores.get_dataset(configs.dataset, configs.task.levels)
  validation = list(pipeline.get_validation_dataset(**_sections(configs, dataset), num_samples=2))
  assert len(validation) == 2
  expected = select_levels(reference, list(configs.task.levels))["thetao"].sel(time="2020-03-03")
  np.testing.assert_allclose(validation[-1][0]["thetao"].isel(batch=0, time=0).values, expected.values, atol=2e-6)
  with pytest.raises(ValueError, match="validation period has 2"):
    pipeline.get_validation_dataset(**_sections(configs, dataset), num_samples=3)


def test_windows_of_several_steps(training_configs, reference):
  """With `steps`, the targets and forcings are the days after the input, one per step and in order, up to train_end in
  training and within the validation period in validation."""
  dataset = stores.get_dataset(training_configs.dataset, training_configs.task.levels)
  sections = _sections(training_configs, dataset)
  one, three = (pipeline.get_map_dataset(**sections, seed=0, steps=steps) for steps in (1, 3))
  sample = three[0]
  assert sample is not None and one[0] is not None
  assert sample[0].sizes["time"] == 1
  days = [np.timedelta64(day, "D") for day in (1, 2, 3)]
  assert sample[1]["time"].values.tolist() == sample[2]["time"].values.tolist() == np.array(days, "m8[ns]").tolist()

  validation = pipeline.get_validation_dataset(**sections, num_samples=1, steps=3)
  window = validation[0]
  assert window is not None
  inputs, targets, _ = window
  expected = select_levels(reference, list(training_configs.task.levels))["thetao"]
  read = [inputs["thetao"].isel(batch=0), targets["thetao"].isel(batch=0)]
  for values, period in zip(read, (["2020-03-02"], ["2020-03-03", "2020-03-04", "2020-03-05"]), strict=True):
    np.testing.assert_allclose(values.values, expected.sel(time=np.array(period, "M8[ns]")).values, atol=2e-6)
  with pytest.raises(ValueError, match="validation period has 1"):
    pipeline.get_validation_dataset(**sections, num_samples=2, steps=3)


def test_steps_longer_than_the_spacing_of_the_inputs_are_rejected(training_configs):
  """With two input days and steps of two days, a prediction fed back would be two days after the last input but taken as
  the next day: an error, not wrong inputs from the second step on. One step, or one input day, is fine."""
  dataset = stores.get_dataset(training_configs.dataset, training_configs.task.levels)
  sections = _sections(training_configs, dataset)
  sections["grain_dataset"] = sections["grain_dataset"].model_copy(update={"target_lead_times": "2D"})
  assert len(pipeline.get_map_dataset(**sections, seed=0, steps=2)) > 0
  sections["task"] = sections["task"].model_copy(update={"input_duration": "2D"})
  assert len(pipeline.get_map_dataset(**sections, seed=0)) > 0
  with pytest.raises(ValueError, match="more than one time"):
    pipeline.get_map_dataset(**sections, seed=0, steps=2)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_stream_with_grain_workers(training_configs, num_workers):
  """Grain workers get the pickled pipeline and reopen the store; batches match those read in this process."""
  # Grain reads absl flags, which the moby-dick CLI marks as parsed.
  flags.FLAGS.mark_as_parsed()
  dataset = stores.get_dataset(training_configs.dataset, training_configs.task.levels)
  grain_runtime = GrainRuntimeConfig(num_workers=num_workers, num_threads=1, prefetch_buffer_size=1)
  stream = pipeline.get_dataset_stream(**_sections(training_configs, dataset), seed=0, grain_runtime=grain_runtime)
  iterator = iter(stream.dataset)
  expected = pipeline.get_map_dataset(**_sections(training_configs, dataset), seed=0)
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
  dataset = stores.get_dataset(training_configs.dataset, training_configs.task.levels)
  grain_runtime = GrainRuntimeConfig(num_workers=1, num_threads=1, prefetch_buffer_size=1)
  stream = pipeline.get_dataset_stream(**_sections(training_configs, dataset), seed=0, grain_runtime=grain_runtime)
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
