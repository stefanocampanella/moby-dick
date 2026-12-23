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
"""Tests of the errors in physical units (mobydick.training.evaluation); tests/test_training_run.py evaluates a trained
model."""

import numpy as np
import pytest
import xarray as xr

from mobydick.training.evaluation import mean_squared_error, summary

COORDINATES = {"level": [0, 1], "lat": [-30.0, 30.0], "lon": [0.0, 120.0, 240.0]}
WEIGHTS = xr.DataArray(np.arange(12.0).reshape(2, 2, 3), dims=("level", "lat", "lon"), coords=COORDINATES)


def _field(seed: int) -> xr.DataArray:
  return WEIGHTS.copy(data=np.random.default_rng(seed).normal(size=WEIGHTS.shape))


def test_the_error_of_an_anomaly_is_that_of_the_field():
  """The same prediction scores the same as a raw field and as an anomaly from any normal: what allows models of the two
  to be compared by these numbers."""
  target, prediction, normal = _field(0), _field(1), 30 + _field(2)
  error = mean_squared_error(prediction, target, WEIGHTS)
  np.testing.assert_allclose(error, mean_squared_error(prediction - normal, target - normal, WEIGHTS), rtol=1e-12)
  expected = [np.average((prediction - target).values[k] ** 2, weights=WEIGHTS.values[k]) for k in range(2)]
  np.testing.assert_allclose(error, expected)


def test_points_without_weight_do_not_count():
  """Land and points outside the loss are left out also where they are missing: NaN times 0 is NaN."""
  target, prediction = _field(0), _field(1)
  expected = mean_squared_error(prediction, target, WEIGHTS)
  assert WEIGHTS.values[0, 0, 0] == 0
  prediction[0, 0, 0] = np.nan
  np.testing.assert_array_equal(mean_squared_error(prediction, target, WEIGHTS), expected)


def test_summary():
  """The table gives the root of the mean over the days, not the mean of the daily roots."""
  errors = xr.Dataset({"zos": (("time", "forecast"), [[1.0, 4.0], [7.0, 4.0]])}, {"forecast": ["model", "persistence"]})
  line = summary(errors).splitlines()[-1].split()
  assert line[0] == "zos" and [float(value) for value in line[1:]] == pytest.approx([2, 2, 1])
