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
"""Tests of the stores training reads (mobydick.data.stores): tendency_std, with the task levels."""

import numpy as np
import pytest
import xarray as xr

from mobydick.data import stores
from mobydick.data.config import SourceConfig


def test_tendency_std_of_the_store(training_configs, tendency_std_path):
  """moby-dick compute-tendency-std writes what training reads: task levels selected, 0 at constant points."""
  source = SourceConfig(path=tendency_std_path)
  tendency_std = stores.get_tendency_std(source, training_configs.task.levels)
  # Every time-dependent variable of the store, the forcings included.
  assert set(tendency_std.data_vars) == {"thetao", "zos", "tp", "tp_wet", "ssrd", "toa_incident_solar_radiation"}
  assert tendency_std["level"].values.tolist() == list(training_configs.task.levels)
  # Land (outside the mask) is 0 in the store at all times: constant, tendency_std 0.
  assert float(tendency_std["thetao"].sel(level=2).isel(lat=0, lon=0)) == 0.0
  assert float(tendency_std["zos"].isel(lat=3, lon=4)) == 0.0
  assert int((tendency_std["thetao"] == 0).sum()) == 2 + 1  # land column at both levels, land below level 0 at level 2


def test_tendency_std_with_missing_values_fails(training_configs, tendency_std_path, tmp_path):
  """Missing values in tendency_std are an error (no filling at training time)."""
  broken = xr.open_zarr(tendency_std_path).load()
  broken["zos"][0, 0] = np.nan
  path = tmp_path / "broken"
  broken.drop_encoding().to_zarr(path, zarr_format=2, consolidated=True)
  source = SourceConfig(path=str(path))
  with pytest.raises(ValueError, match="zos has missing or negative values"):
    stores.get_tendency_std(source, training_configs.task.levels)
