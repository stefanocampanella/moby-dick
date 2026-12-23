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
"""Tests of the mask of the grid (mobydick.data.mask) and its command, on the local copy of the synthetic dataset."""

import numpy as np
import pytest
import xarray as xr
from click.testing import CliRunner

from mobydick.data import commands, icechunk_store
from mobydick.data.config import MaskConfig
from mobydick.data.mask import get_mask
from mobydick.data.source import open_store
from mobydick.geometry.grid import get_grid


@pytest.fixture
def dataset(local_copy_path) -> xr.Dataset:
  return open_store(local_copy_path, 2)


class TestMask:
  @pytest.mark.parametrize("level", [0, 1])
  def test_get_mask(self, dataset, inputs, level):
    """The mask at a depth position is boolean (lat, lon), without depth."""
    mask = get_mask(dataset, MaskConfig(level=level))
    assert mask.dtype == bool
    assert mask.dims == ("lat", "lon")
    assert "depth" not in mask.coords
    expected = inputs[0]["seafrac"].isel(depth=level).values > 0
    np.testing.assert_array_equal(mask.values, expected)
    np.testing.assert_array_equal(mask["lat"].values, inputs[0]["lat"].values)

  def test_rejects_time_dependent_variables(self, dataset):
    """A mask must be static."""
    with pytest.raises(ValueError, match="depends on time"):
      get_mask(dataset, MaskConfig(name="thetao"))

  def test_rejects_unknown_variables(self, dataset):
    """The mask variable must exist."""
    with pytest.raises(ValueError, match="not in the dataset"):
      get_mask(dataset, MaskConfig(name="missing"))

  def test_rejects_levels_of_variables_without_depth(self, dataset):
    """Only masks with depth have levels other than 0."""
    with pytest.raises(ValueError, match="no depth dimension"):
      get_mask(dataset, MaskConfig(name="deptho", level=1))

  def test_rejects_masks_without_points(self, dataset):
    """A mask that is positive nowhere (the wrong variable, or missing data) is an error, not a grid without ocean."""
    with pytest.raises(ValueError, match="positive nowhere"):
      get_mask(dataset.assign(seafrac=dataset["seafrac"] * np.nan), MaskConfig())

  def test_cli_writes_the_mask_read_by_training(self, mask_path, dataset):
    """The store holds one boolean DataArray, which training reads as its grid (get_grid)."""
    grid = get_grid(mask_path)
    expected = get_mask(dataset, MaskConfig())
    np.testing.assert_array_equal(grid.mask, expected.transpose("lat", "lon").values)
    np.testing.assert_array_equal(grid.lat, expected["lat"].values)
    np.testing.assert_array_equal(grid.lon, expected["lon"].values)
    attrs = xr.open_dataarray(mask_path, engine="zarr").attrs
    assert "moby-dick compute-mask" in attrs["history"]
    assert attrs["input_dataset_snapshot"] == icechunk_store.read_session(attrs["input_dataset"]).snapshot_id

  def test_cli_float_mask_with_a_nan_fill(self, inputs, tmp_path, write_repository):
    """A float sea fraction with a NaN fill (as ARCO-OCEAN v2's seafrac) gives a boolean mask of its positive points,
    through the local copy: the fill of the source must not become the fill of the boolean store, which would read every
    True as missing, and NaN (here on land) is not sea, although NaN casts to True."""
    sea = inputs[0]["seafrac"] > 0
    seafrac = xr.where(sea, inputs[0]["seafrac"], np.float32(np.nan)).astype(np.float32)
    dataset = xr.Dataset({"seafrac": seafrac})
    dataset["seafrac"].encoding["_FillValue"] = np.float32(np.nan)
    write_repository(tmp_path / "dataset", {None: dataset})
    copy, output = str(tmp_path / "copy.zarr"), str(tmp_path / "mask")
    for command, arguments in (
      (commands.download, [str(tmp_path / "dataset"), copy]),
      (commands.compute_mask, [copy, output]),
    ):
      result = CliRunner().invoke(command, [*arguments, "--log-level", "warning"])
      assert result.exit_code == 0, result.output
    mask = xr.open_dataarray(output, engine="zarr").load()
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask.values, inputs[0]["seafrac"].isel(depth=0).values > 0)

  def test_cli_requires_overwrite(self, local_copy_path, tmp_path):
    """The mask CLI refuses to replace an existing store without --overwrite."""
    output = tmp_path / "mask"
    arguments = [local_copy_path, str(output), "--log-level", "warning"]
    assert CliRunner().invoke(commands.compute_mask, arguments).exit_code == 0
    result = CliRunner().invoke(commands.compute_mask, arguments)
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert CliRunner().invoke(commands.compute_mask, [*arguments, "--overwrite"]).exit_code == 0

  def test_cli_level_from_config(self, local_copy_path, inputs, tmp_path):
    """The mask level comes from the config."""
    config_path = tmp_path / "mask.toml"
    config_path.write_text("level = 1\n")
    output = tmp_path / "mask"
    result = CliRunner().invoke(commands.compute_mask, [local_copy_path, str(output), "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    mask = xr.open_dataarray(output, engine="zarr").load()
    np.testing.assert_array_equal(mask.values, inputs[0]["seafrac"].isel(depth=1).values > 0)
