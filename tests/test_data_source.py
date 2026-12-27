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
"""Tests of the windows of the standardized anomaly store (mobydick.data.source.StandardizedAnomalySource).

The synthetic store is written by moby-dick standardize from the inputs of conftest.py; `reference` holds the same
standardized anomalies computed directly.
"""

import pickle

import numpy as np
import pytest
import xarray as xr

from mobydick.data.source import StandardizedAnomalySource, get_tensorstore_context, select_levels

# Zero-based depth positions in a non-sorted order, to check that the order is kept.
LEVELS = [2, 0]


def _expected_window(reference: xr.Dataset, start: int, size: int) -> xr.Dataset:
  """The window of the reference as the dataloader returns it: selected levels, batch dimension, relative time."""
  window = select_levels(reference, LEVELS).isel(time=slice(start, start + size))
  window = window.expand_dims(dim="batch", axis=0)
  window = window.assign_coords({"datetime": window["time"].expand_dims(dim="batch", axis=0)})
  return window.assign_coords(time=window["time"] - window["time"][0])


@pytest.fixture
def source(standardized_path) -> StandardizedAnomalySource:
  return StandardizedAnomalySource(standardized_path, levels=LEVELS, window_size=3, io_threads=2)


def test_tensorstore_context():
  """The context limits all TensorStore concurrency resources to io_threads, with optional S3 credentials."""
  limits = {"data_copy_concurrency": {"limit": 7}, "file_io_concurrency": {"limit": 7}}
  limits["s3_request_concurrency"] = {"limit": 7}
  assert get_tensorstore_context(7).spec.to_json() == limits
  context = get_tensorstore_context(7, {"type": "anonymous"})
  assert context.spec.to_json() == {**limits, "aws_credentials": {"type": "anonymous"}}


def test_select_levels_keeps_order_and_depth(reference):
  """Levels are selected by depth position, in the given order, keeping the depth coordinate along them."""
  selected = select_levels(reference, LEVELS)
  assert selected["level"].values.tolist() == LEVELS
  np.testing.assert_array_equal(selected["depth"].values, reference["depth"].values[LEVELS])
  with pytest.raises(ValueError, match="zero levels"):
    select_levels(reference, slice(5, None))


@pytest.mark.parametrize("start", [0, 5, 12])
def test_window_matches_the_reference(source, reference, start):
  """A window holds the reference values (float32) with a batch dimension, datetime and time relative to its start."""
  window = source[start]
  expected = _expected_window(reference, start, 3)
  assert set(window.data_vars) == set(expected.data_vars)
  for name, values in expected.data_vars.items():
    assert window[name].dtype == np.float32, name
    assert window[name].dims == values.dims, name
    np.testing.assert_allclose(window[name].values, values.values, rtol=1e-6, atol=1e-6, err_msg=name)
  for coord in ("time", "datetime", "level", "depth", "lat", "lon"):
    np.testing.assert_array_equal(window[coord].values, expected[coord].values, err_msg=coord)
  assert window["time"].values[0] == np.timedelta64(0, "ns")


def test_length_and_end_date(standardized_path, reference):
  """One window per start day; end_date (the training split) is the last day of the last window."""
  num_days = reference.sizes["time"]
  assert len(StandardizedAnomalySource(standardized_path, levels=LEVELS, window_size=3)) == num_days - 2
  source = StandardizedAnomalySource(standardized_path, levels=LEVELS, window_size=3, end_date="2020-03-01")
  assert len(source) == (np.datetime64("2020-03-01") - np.datetime64("2020-02-20")).astype(int) + 1 - 2
  assert source[len(source) - 1]["datetime"].values[0, -1] == np.datetime64("2020-03-01")


def test_invalid_window_size(standardized_path, reference):
  """A window longer than the store is rejected."""
  with pytest.raises(ValueError, match="window_size"):
    StandardizedAnomalySource(standardized_path, levels=LEVELS, window_size=reference.sizes["time"] + 1)


def test_pickled_source_reopens_the_store(source):
  """Grain workers receive pickled sources: the open store is not pickled, but reopened."""
  window = source[4]
  restored = pickle.loads(pickle.dumps(source))
  assert restored._dataset is None
  xr.testing.assert_identical(restored[4], window)
