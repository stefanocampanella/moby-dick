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
"""Tests of the local copy of the dataset (mobydick.data.download): values, layout, attributes and selections."""

import json
import pathlib

import icechunk
import numpy as np
import pytest
import xarray as xr
from click.testing import CliRunner

from mobydick.data import commands, icechunk_store, zarr_store
from mobydick.data.source import open_store


def _download(repository_path, output, *options: str):
  return CliRunner().invoke(commands.download, [repository_path, str(output), "--log-level", "warning", *options])


@pytest.fixture
def output(tmp_path):
  return tmp_path / "copy.zarr"


def _assert_same(copy: xr.Dataset, source: xr.Dataset):
  for name, values in source.variables.items():
    assert copy[name].dims == values.dims and copy[name].dtype == values.dtype, name
    np.testing.assert_array_equal(copy[name].values, values.values, err_msg=str(name))


@pytest.mark.parametrize("reader", ["tensorstore", "zarr"])
def test_copy_equals_the_source(repository_path, raw, output, reader):
  """Without settings, every variable and coordinate is copied bit for bit, NaN on land included (the statistics tell
  land from missing data by it), whichever library reads the copy."""
  result = _download(repository_path, output, "--set", "time_shard=4", "--set", "depth_time_shard=2")
  assert result.exit_code == 0, result.output
  copy = open_store(str(output), 2) if reader == "tensorstore" else xr.open_zarr(output)
  source = icechunk_store.open_input(icechunk_store.read_session(repository_path))
  assert set(copy.variables) == set(source.variables)
  _assert_same(copy, source)
  assert np.isnan(copy["thetao"].values).any()


def test_layout(repository_path, output):
  """One chunk per day and level, in shards along time of the sizes set; static fields whole; consolidated metadata, so
  that the store can be read from object storage as it is."""
  assert _download(repository_path, output, "--set", "time_shard=4", "--set", "depth_time_shard=2").exit_code == 0
  metadata = json.loads((output / "zarr.json").read_text())
  assert metadata["zarr_format"] == 3 and "thetao" in metadata["consolidated_metadata"]["metadata"]

  def layout(name):
    array = json.loads((output / name / "zarr.json").read_text())
    codec = array["codecs"][0]
    return array["chunk_grid"]["configuration"]["chunk_shape"], codec.get("configuration", {}).get("chunk_shape")

  assert layout("thetao") == ([2, 3, 4, 5], [1, 1, 4, 5])
  assert layout("zos") == ([4, 4, 5], [1, 4, 5])
  assert layout("seafrac")[0] == [3, 4, 5]


def test_attributes(repository_path, output):
  """The copy says which snapshot it is and with which settings it was made, the `--set` ones included: everything
  computed from it can be traced to a version of the dataset."""
  assert _download(repository_path, output, "--set", 'variables=["zos", "seafrac"]').exit_code == 0
  attrs = open_store(str(output), 2).attrs
  assert attrs["input_dataset"] == repository_path
  assert attrs["input_dataset_snapshot"] == icechunk_store.read_session(repository_path).snapshot_id
  assert json.loads(attrs["settings"])["variables"] == ["zos", "seafrac"]


def test_variables_and_period(repository_path, raw, output):
  """Only the variables and days set are copied (the last day included), with every coordinate: the bounds, which
  no variable selected has the second dimension of, are needed for the loss weights."""
  options = ["--set", 'variables=["zos", "thetao"]', "--set", 'period=["2020-02-28", "2020-03-01"]']
  assert _download(repository_path, output, *options).exit_code == 0
  copy = open_store(str(output), 2)
  assert set(copy.data_vars) == {"zos", "thetao"} and "depth_bnds" in copy.coords
  days = raw.sel(time=slice("2020-02-28", "2020-03-01"))
  np.testing.assert_array_equal(copy["time"].values, days["time"].values)
  for name in ("zos", "thetao"):
    np.testing.assert_array_equal(copy[name].values, days[name].values)


@pytest.mark.parametrize(
  ("setting", "message"),
  [('variables=["waves"]', "not in the dataset"), ('period=["1990-01-01", "1990-01-02"]', "No timesteps")],
)
def test_empty_selections_fail(repository_path, output, setting, message):
  """A variable the dataset lacks, or a period without days, is an error instead of a store without them."""
  result = _download(repository_path, output, "--set", setting)
  assert result.exit_code != 0 and message in str(result.exception)
  assert not output.exists()


def test_existing_output_requires_overwrite(repository_path, output):
  """An existing copy, hours of work at full resolution, is replaced only with --overwrite."""
  assert _download(repository_path, output).exit_code == 0
  result = _download(repository_path, output)
  assert result.exit_code != 0 and "--overwrite" in result.output
  assert _download(repository_path, output, "--overwrite").exit_code == 0


def test_an_interrupted_copy_is_not_taken_for_a_complete_one(repository_path, output, monkeypatch):
  """A copy whose writing fails leaves nothing at OUTPUT, where it would open with missing values in place of the data
  not yet written; the next run with --overwrite writes it whole."""
  store = zarr_store.dask.array.store
  monkeypatch.setattr(zarr_store.dask.array, "store", lambda *args, **kwargs: 1 / 0)
  assert _download(repository_path, output).exit_code != 0
  assert not output.exists()
  monkeypatch.setattr(zarr_store.dask.array, "store", store)
  assert _download(repository_path, output, "--overwrite").exit_code == 0
  assert [path.name for path in output.parent.iterdir()] == [output.name]
  assert np.isfinite(open_store(str(output), 2)["ssrd"].values).all()


def test_a_copy_being_written_is_not_deleted(repository_path, output):
  """The same command given twice (a job submitted again) does not delete the hours of work of the first, still
  writing: only --overwrite does."""
  partial = output.with_name(output.name + ".partial")
  (partial / "thetao").mkdir(parents=True)
  result = _download(repository_path, output)
  assert result.exit_code != 0 and "another run" in str(result.exception)
  assert (partial / "thetao").exists()


def test_scalars_and_integers_with_missing_values(tmp_path, output):
  """A scalar variable (a grid mapping) is copied, and an integer one keeps the value that marks missing data: without
  it, whoever reads the copy would take it for data."""
  days = np.arange("2020-01-01", "2020-01-04", dtype="datetime64[D]").astype("datetime64[ns]")
  source = xr.Dataset({"crs": ((), np.int32(4326)), "flag": ("time", np.array([1, -9, 1], np.int16))}, {"time": days})
  source["flag"].attrs["_FillValue"] = np.int16(-9)
  repository = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repository")))
  session = repository.writable_session("main")
  source.to_zarr(session.store, zarr_format=3, consolidated=False)
  session.commit("scalars")
  result = _download(str(tmp_path / "repository"), output)
  assert result.exit_code == 0, result.output
  with xr.open_zarr(output) as copy:
    assert int(copy["crs"]) == 4326
    np.testing.assert_array_equal(copy["flag"].values, [1, np.nan, 1])


def test_an_input_is_never_replaced(repository_path, tmp_path):
  """OUTPUT given as the input, or as a directory that holds it, is refused also with --overwrite, which would delete the
  input: the local copy is days of downloads at full resolution."""
  for output in (pathlib.Path(repository_path), pathlib.Path(repository_path).parent):
    result = _download(repository_path, output, "--overwrite")
    assert result.exit_code != 0 and "input" in result.output
  assert pathlib.Path(repository_path).exists()
