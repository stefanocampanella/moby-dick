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
"""Tests of the statistics that normalize the training store (mobydick.data.scales) and its command."""

import numpy as np
import pytest
import xarray as xr
from click.testing import CliRunner

from mobydick.data import commands, scales
from mobydick.data.config import ScalesConfig
from mobydick.data.source import open_store


@pytest.fixture
def store(training_store_path) -> xr.Dataset:
  return open_store(training_store_path, 2)


@pytest.mark.parametrize("block", [2, 5, 1000])
def test_level_statistics(monkeypatch, block):
  """The statistics equal those computed with all days at once, whatever the blocks the days are read in: the change
  between the last day of a block and the first of the next counts too. Cells without weight do not count, whatever
  their values."""
  monkeypatch.setattr(scales, "_BLOCK", block)
  rng = np.random.default_rng(0)
  values, weights = 5 + rng.normal(size=(11, 3, 4)), rng.random((3, 4))
  weights[1, 2] = 0.0
  mean = (values * weights).sum() / (11 * weights.sum())
  std = np.sqrt((((values - mean) ** 2) * weights).sum() / (11 * weights.sum()))
  changes = np.sqrt((np.diff(values, axis=0) ** 2 * weights).sum() / (10 * weights.sum()))
  values[:, 1, 2] = np.nan
  series = xr.DataArray(values, dims=("time", "lat", "lon"))
  np.testing.assert_allclose(scales.level_statistics(series, weights), (mean, std, changes), rtol=1e-12)


def test_statistics_of_the_store(store):
  """Every variable that varies in time has its statistics per level, weighted by the sea area at that level; static
  fields have none. The mean of anomalies is 0, so subtracting it changes nothing for them."""
  result = scales.compute(store, ScalesConfig())
  assert set(result.data_vars) == {"thetao", "zos", "ssrd", "tp", "tp_wet", "toa_incident_solar_radiation"}
  assert result["thetao"].dims == ("statistic", "depth") and result["zos"].dims == ("statistic",)
  area = store["areacello"].values.astype(float) * store["seafrac"].values
  values = store["thetao"].values.astype(float)
  for level in range(3):
    mean, std, changes = result["thetao"].isel(depth=level).values
    weights = np.broadcast_to(area[level], values[:, level].shape)
    assert std == pytest.approx(np.sqrt(np.average(values[:, level] ** 2, weights=weights) - mean**2), rel=1e-5)
    differences = np.diff(values[:, level], axis=0)
    assert changes == pytest.approx(np.sqrt(np.average(differences**2, weights=weights[1:])), rel=1e-5)
    assert abs(mean) < 1e-6 * std
  assert abs(result["ssrd"].sel(statistic="mean")) < 1e-6 * result["ssrd"].sel(statistic="std")


def test_only_the_days_of_the_climatology(store):
  """Days after the period of the climatology do not enter the scales: no validation day in the normalization."""
  period = ["2020-02-20", "2020-02-29"]
  short = scales.compute(store.assign_attrs(climatology_period=period), ScalesConfig())
  expected = scales.compute(store.sel(time=slice(*period)).assign_attrs(climatology_period=period), ScalesConfig())
  xr.testing.assert_equal(short, expected)
  assert not short["zos"].equals(scales.compute(store, ScalesConfig())["zos"])


def test_constant_variables_fail(store):
  """A variable that is constant at a level, or has missing values, has no scale: an error, naming it."""
  constant = store.load().copy(deep=True)
  constant["thetao"][:, 1] = 3.0
  with pytest.raises(ValueError, match="thetao, level 1"):
    scales.compute(constant, ScalesConfig())
  constant["thetao"][:, 1] = store["thetao"][:, 1]
  constant["zos"][2, 1, 1] = np.nan
  with pytest.raises(ValueError, match="zos, level 0"):
    scales.compute(constant, ScalesConfig())


def test_a_constant_cell_is_no_special_case(store):
  """A sea cell whose anomalies are all 0, as near-constant deep salinity, leaves the scales of its level finite: the
  normalization needs no floor nor rule for it."""
  constant = store.load().copy(deep=True)
  constant["thetao"][:, 2, 1, 1] = 0.0
  result = scales.compute(constant, ScalesConfig())["thetao"].isel(depth=2)
  assert np.isfinite(result.values).all() and (result.values[1:] > 0).all()


def test_command(training_store_path, scales_path, store):
  """moby-dick compute-scales writes the statistics with the attributes of the store, and replaces nothing without
  --overwrite."""
  written = open_store(scales_path, 1)
  xr.testing.assert_allclose(written.load(), scales.compute(store, ScalesConfig()))
  assert written.attrs["input_dataset_snapshot"] == store.attrs["input_dataset_snapshot"]
  assert written.attrs["anomalies"] == store.attrs["anomalies"]
  assert CliRunner().invoke(commands.compute_scales, [training_store_path, scales_path]).exit_code != 0
