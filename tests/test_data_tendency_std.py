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
"""Tests of the standard deviation of the daily changes of the training store (mobydick.data.tendency_std)."""

import json

import numpy as np
import pytest
import xarray as xr
import xarray_tensorstore
from click.testing import CliRunner

from mobydick.data import commands
from mobydick.data.config import TendencyStdConfig
from mobydick.data.source import open_store
from mobydick.data.tendency_std import tendency_std


class TestTendencyStd:
  @staticmethod
  def _expected(values: np.ndarray) -> np.ndarray:
    diffs = np.diff(values.astype(np.float64), axis=0)
    return np.sqrt(np.mean(diffs * diffs, axis=0)).astype(np.float32)

  @pytest.fixture
  def store(self, training_store_path) -> xr.Dataset:
    return open_store(training_store_path, 2)

  def test_matches_the_reference(self, store):
    """tendency_std equals the direct computation of the rules."""
    result = tendency_std(store, TendencyStdConfig(time_chunk=4)).compute()
    assert set(result.data_vars) == {"thetao", "zos", "tp", "tp_wet", "ssrd", "toa_incident_solar_radiation"}
    for name, values in result.data_vars.items():
      assert values.dtype == np.float32
      assert "time" not in values.dims
      source = xarray_tensorstore.read(store[name]).values
      np.testing.assert_allclose(values.values, self._expected(source), rtol=1e-6, err_msg=name)
    # Below the first level, the land point is 0 in the store at all times: constant, 0 here.
    assert result["thetao"].isel(depth=1, lat=0, lon=0) == 0

  def test_variables(self, store):
    """A subset of time-dependent variables can be computed; static ones are rejected."""
    result = tendency_std(store, TendencyStdConfig(variables=["zos"]))
    assert list(result.data_vars) == ["zos"]
    with pytest.raises(ValueError, match="deptho"):
      tendency_std(store, TendencyStdConfig(variables=["zos", "deptho"]))

  def test_period(self, store):
    """With a period, only the differences between its days count (inclusive), and the period is recorded."""
    configs = TendencyStdConfig(variables=["zos"], period=("2020-02-25", "2020-03-01"))
    result = tendency_std(store, configs).compute()
    source = xarray_tensorstore.read(store["zos"].sel(time=slice("2020-02-25", "2020-03-01"))).values
    assert source.shape[0] == 6
    np.testing.assert_allclose(result["zos"].values, self._expected(source), rtol=1e-6)
    assert result.attrs["period"] == ["2020-02-25", "2020-03-01"]
    assert "2020-02-25 to 2020-03-01" in result.attrs["history"]
    with pytest.raises(ValueError, match="Fewer than two timesteps"):
      tendency_std(store, TendencyStdConfig(period=("2030-01-01", "2030-12-31")))

  def test_attributes(self, store):
    """Configured attributes and the history are written."""
    result = tendency_std(store, TendencyStdConfig(attrs={"title": "Tendencies"}))
    assert result.attrs["title"] == "Tendencies"
    assert "moby-dick compute-tendency-std" in result.attrs["history"]
    assert "moby-dick make-training-store" in result.attrs["history"]

  def test_cli(self, training_store_path, store, tmp_path):
    """The store has one chunk per depth level (stores.get_tendency_std reads it: test_data_stores.py)."""
    output = tmp_path / "tendency_std"
    arguments = [training_store_path, str(output), "--log-level", "warning"]
    result = CliRunner().invoke(commands.compute_tendency_std, arguments)
    assert result.exit_code == 0, result.output
    metadata = json.loads((output / ".zmetadata").read_text())["metadata"]
    assert metadata["thetao/.zarray"]["chunks"] == [1, 4, 5]
    written = xr.open_zarr(output).load()
    expected = self._expected(xarray_tensorstore.read(store["thetao"]).values)
    np.testing.assert_allclose(written["thetao"].values, expected, rtol=1e-6)
    assert CliRunner().invoke(commands.compute_tendency_std, arguments).exit_code != 0
