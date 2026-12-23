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
"""Tests of the stores training reads (mobydick.data.stores): the scales, with the task levels."""

import json

import numpy as np
import pytest

from mobydick.data import stores
from mobydick.data.source import open_store


def test_scales_at_the_task_levels(training_configs, scales_path):
  """The scales are those of compute-scales at the task's levels, in their order, one dataset per statistic, so that
  they broadcast against the inputs by level."""
  scales = stores.get_scales(scales_path, training_configs.task.levels)
  written = open_store(scales_path, 1)
  assert list(training_configs.task.levels) == [2, 0]
  for index, values in enumerate(scales):
    assert values["thetao"].dims == ("level",) and values["thetao"]["level"].values.tolist() == [2, 0]
    np.testing.assert_array_equal(values["thetao"].values, written["thetao"].values[index, [2, 0]])
    assert values["zos"].ndim == 0
  assert (scales.std["thetao"] > 0).all() and (scales.diff_std["thetao"] > 0).all()


def test_variables_without_scales_must_be_listed(training_configs, scales_path):
  """An input without scales that is not listed as passed as it is stops the training, instead of reaching the model in
  its units."""
  scales, store = stores.get_scales(scales_path, "all"), stores.get_dataset(training_configs.dataset, "all")
  stores.check_scales(scales, store, ["thetao", "deptho"], ["deptho"])
  with pytest.raises(ValueError, match="deptho.*skip_names"):
    stores.check_scales(scales, store, ["thetao", "deptho"], [])


def test_scales_of_another_store_are_refused(training_configs, scales_path):
  """The scales of anomalies are refused for a store of raw fields, which has the same variables: raw salinity, about 35
  psu, over the standard deviation of its anomalies would train without an error."""
  scales, store = stores.get_scales(scales_path, "all"), stores.get_dataset(training_configs.dataset, "all")
  with pytest.raises(ValueError, match="anomalies is"):
    stores.check_scales(scales, store.assign_attrs(anomalies=[]), ["thetao"], [])
  with pytest.raises(ValueError, match="snapshot"):
    stores.check_scales(scales, store.assign_attrs(input_dataset_snapshot="other"), ["thetao"], [])
  toa = json.loads(store.attrs["settings"])
  toa["toa"]["scale"] = 1.0
  with pytest.raises(ValueError, match="toa"):
    stores.check_scales(scales, store.assign_attrs(settings=json.dumps(toa)), ["thetao"], [])
  threads = json.loads(store.attrs["settings"]) | {"num_workers": 99}
  stores.check_scales(scales, store.assign_attrs(settings=json.dumps(threads)), ["thetao"], [])


def test_residual_scales_of_other_data_are_refused(training_configs, scales_path):
  """The residual scales may come from a store with other anomalies, but not from another dataset (the same variables at
  another resolution have scales of the same shape) or other days."""
  scales, store = stores.get_scales(scales_path, "all").diff_std, stores.get_dataset(training_configs.dataset, "all")
  stores.check_residual_scales(scales, store.assign_attrs(anomalies=[]), ["thetao"])
  for name in ("input_dataset_snapshot", "climatology_period"):
    with pytest.raises(ValueError, match=name):
      stores.check_residual_scales(scales, store.assign_attrs({name: "other"}), ["thetao"])
  with pytest.raises(ValueError, match="deptho"):
    stores.check_residual_scales(scales, store, ["deptho"])
