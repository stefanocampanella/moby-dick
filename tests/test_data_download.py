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
"""Tests of the preprocessing commands (download.py): the climatology index, Icechunk inputs and their snapshots, the
standardization rules, the store layouts written in Zarr v2 and v3, the CLIs, the mask, and tendency_std.

Inputs are the synthetic dataset, climatology and anomaly_std of conftest.py, in local Icechunk repositories;
`reference` holds their standardized anomalies computed directly by the rules.
"""

import json
import types

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xarray_tensorstore
from click.testing import CliRunner

from mobydick.data import commands, download
from mobydick.data.config import DownloadConfig, MaskDownloadConfig, TendencyStdConfig
from mobydick.data.source import get_tensorstore_context
from mobydick.geometry.grid import get_grid

V2 = {"zarr_format": 2}
V3_LEXI = {"zarr_format": 3, "time_shard": 4, "depth_time_shard": 2}
V3_COLEXI = {**V3_LEXI, "subchunk_order": "colexicographic"}
FORMATS = pytest.mark.parametrize("settings", [V2, V3_LEXI, V3_COLEXI], ids=["v2", "v3_lexi", "v3_colexi"])


@pytest.fixture
def opened_inputs(input_paths) -> tuple[xr.Dataset, ...]:
  dataset_path, statistics_path = input_paths
  statistics = download.read_session(statistics_path)
  return (
    download.open_input(download.read_session(dataset_path)),
    download.open_input(statistics, "climatology"),
    download.open_input(statistics, "anomaly_std"),
  )


def _write(opened_inputs, output_path, configs: DownloadConfig) -> xr.Dataset:
  standardized = download.standardize(*opened_inputs, configs)
  with dask.config.set(scheduler="threads", num_workers=2):
    download.write(standardized, output_path, configs, get_tensorstore_context(configs.io_threads))
  return standardized


def _climatology_index(dates) -> np.ndarray:
  return download.climatology_index(xr.DataArray(pd.to_datetime(dates), dims="time"))


@pytest.mark.parametrize(
  ("date", "expected"),
  [
    ("2019-01-01", 0),
    ("2019-02-27", 57),
    ("2019-02-28", 58),
    ("2019-03-01", 59),
    ("2019-12-31", 364),
    ("2020-01-01", 0),
    ("2020-02-27", 57),
    ("2020-02-28", 58),
    ("2020-02-29", 58),
    ("2020-03-01", 59),
    ("2020-12-31", 364),
  ],
)
def test_climatology_index(date, expected):
  """Day of the 365-day climatology: Feb 29 reuses Feb 28, later leap-year days shift back."""
  assert _climatology_index([date]).tolist() == [expected]


@pytest.mark.parametrize("year", [2019, 2020, 2000, 2100])
def test_climatology_index_covers_the_climatology(year):
  """Every year maps onto all 365 days, in order."""
  index = _climatology_index(pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"))
  np.testing.assert_array_equal(np.unique(index), np.arange(365))
  assert np.all(np.diff(index) >= 0)


def _assert_equal_to_reference(written: xr.Dataset, reference: xr.Dataset):
  assert set(written.data_vars) == set(reference.data_vars)
  for name, values in reference.data_vars.items():
    assert written[name].dtype == np.float32, name
    assert written[name].dims == values.dims, name
    np.testing.assert_allclose(written[name].values, values.values, rtol=1e-6, atol=1e-6, err_msg=name)
  np.testing.assert_array_equal(written["time"].values, reference["time"].values)


class TestInputs:
  @pytest.fixture(scope="class")
  def versions(self, inputs, tmp_path_factory, write_repository) -> tuple[str, list[str]]:
    """A dataset repository with two snapshots on main (zos + 1 in the second), a tag on the first and a branch."""
    import icechunk

    path = tmp_path_factory.mktemp("versions") / "dataset"
    first = write_repository(path, {None: inputs[0]}, "first")
    repository = icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))
    session = repository.writable_session("main")
    (inputs[0][["zos"]] + 1).to_zarr(session.store, zarr_format=3, consolidated=False, mode="a")
    second = session.commit("second")
    repository.create_tag("v1", first)
    repository.create_branch("old", first)
    return str(path), [first, second]

  @pytest.mark.parametrize(("ref", "version"), [("main", 1), ("v1", 0), ("old", 0), (None, 0)])
  def test_read_session_resolves_branches_tags_and_snapshots(self, versions, inputs, ref, version):
    """A ref is a branch, a tag or a snapshot id (None here: the first snapshot's id); the session is at it."""
    path, snapshots = versions
    session = download.read_session(path, snapshots[0] if ref is None else ref)
    assert session.snapshot_id == snapshots[version]
    zos = download.open_input(session)["zos"].values
    np.testing.assert_array_equal(zos, inputs[0]["zos"].values + version)

  def test_unknown_ref_fails(self, versions):
    """A ref that is no branch, tag or snapshot id fails."""
    with pytest.raises(Exception, match="(?i)snapshot|ref|invalid|not found"):
      download.read_session(versions[0], "nonexistent")

  def test_s3_region(self, monkeypatch):
    """S3 repositories are opened anonymously in the given region: the S3 client fails without one where the
    environment sets none."""
    import icechunk

    calls = []
    repository = types.SimpleNamespace(list_branches=lambda: ["main"], readonly_session=lambda branch: branch)
    monkeypatch.setattr(icechunk, "s3_storage", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(icechunk.Repository, "open", lambda storage: repository)
    assert download.read_session("s3://bucket/some/prefix/", region="eu-south-1") == "main"
    assert calls == [{"bucket": "bucket", "prefix": "some/prefix", "region": "eu-south-1", "anonymous": True}]

  def test_only_local_paths_and_s3(self):
    """Locations other than a local path or s3://bucket/prefix are rejected."""
    with pytest.raises(ValueError, match="s3://bucket/prefix"):
      download.read_session("gs://bucket/prefix")


def test_open_input_keeps_masks_undecoded(opened_inputs, inputs):
  """Inputs are read undecoded (masks stay int8), with time decoded."""
  dataset, _, _ = opened_inputs
  assert dataset["glorys_mask"].dtype == np.int8
  assert np.issubdtype(dataset["time"].dtype, np.datetime64)
  np.testing.assert_array_equal(dataset["thetao"].values, inputs[0]["thetao"].values)


class TestStandardize:
  def test_matches_the_reference(self, opened_inputs, reference, download_settings):
    """The standardization (or tendency_std) equals the direct computation of the rules."""
    standardized = download.standardize(*opened_inputs, DownloadConfig.model_validate(download_settings)).compute()
    _assert_equal_to_reference(standardized, reference)
    assert all(np.isfinite(values).all() for values in standardized.data_vars.values())
    assert "moby-dick download" in standardized.attrs["history"]

  @pytest.fixture
  def standardized(self, opened_inputs, download_settings) -> xr.Dataset:
    return download.standardize(*opened_inputs, DownloadConfig.model_validate(download_settings)).compute()

  def test_zero_outside_the_masks(self, standardized, inputs, special_points):
    """Values outside a variable's mask are 0: land below the surface, the land column."""
    land = ~inputs[0]["glorys_mask"].astype(bool)
    assert (standardized["thetao"].where(land) == 0).sum() == land.sum() * standardized.sizes["time"]
    lat, lon = special_points["land_column"]
    assert (standardized["zos"].isel(lat=lat, lon=lon) == 0).all()
    assert standardized["deptho"].isel(lat=lat, lon=lon) == 0

  def test_equal_to_the_climatology_is_zero(self, standardized, inputs, special_points):
    """A zero anomaly_std gives z = 0 where the value equals the climatology, and (x - c) / floor elsewhere."""
    dataset, climatology, anomaly_std = inputs
    day = pd.Timestamp("2020-03-01")
    assert standardized["zos"].sel(time=day)[special_points["zos_equal"]] == 0
    point = special_points["zos_unequal"]
    floor = anomaly_std["zos"].where(anomaly_std["zos"] > 0).min()
    expected = (dataset["zos"].sel(time=day)[point] - climatology["zos"][(59, *point)]) / floor
    np.testing.assert_allclose(standardized["zos"].sel(time=day)[point], expected, rtol=1e-6)

  def test_values_within_the_tolerance_are_zero(self, opened_inputs, download_settings):
    """A value within the tolerance of the climatology has z = 0."""
    dataset, climatology, anomaly_std = (xarray_tensorstore.read(data).compute() for data in opened_inputs)
    shifted = dataset.copy(deep=True)
    # One float32 epsilon away from the climatology, with a tiny anomaly_std: within the tolerance of 4.
    day, point = 3, (2, 2)
    mean = float(climatology["zos"][(dataset.indexes["time"][day].dayofyear - 1, *point)])
    shifted["zos"][(day, *point)] = np.float32(mean) * (1 + np.finfo(np.float32).eps)
    configs = DownloadConfig.model_validate(download_settings)
    standardized = download.standardize(shifted, climatology, anomaly_std, configs).compute()
    assert standardized["zos"][(day, *point)] == 0
    loose = DownloadConfig.model_validate({**download_settings, "equal_tolerance": 1e-3})
    assert download.standardize(shifted, climatology, anomaly_std, loose).compute()["zos"][(day, *point)] != 0

  def test_static_variables(self, standardized, inputs):
    """Time-dependent but constant in fact: the first timestep, min-max normalized."""
    assert standardized["lsm"].dims == ("lat", "lon")
    lsm = inputs[0]["lsm"].isel(time=0)
    np.testing.assert_allclose(standardized["lsm"], (lsm - lsm.min()) / (lsm.max() - lsm.min()), rtol=1e-6)

  def test_non_finite_values_inside_masks_fail(self, opened_inputs, download_settings):
    """Missing values inside a mask (or without a mask) are an error."""
    dataset, climatology, anomaly_std = (xarray_tensorstore.read(data).compute() for data in opened_inputs)
    broken = dataset.copy(deep=True)
    broken["zos"][(2, 1, 2)] = np.nan
    configs = DownloadConfig.model_validate(download_settings)
    with pytest.raises(ValueError, match="zos: non-finite values inside its mask"):
      download.standardize(broken, climatology, anomaly_std, configs).compute()
    # Without masks, the missing values of the land points fail too.
    with pytest.raises(ValueError, match="non-finite"):
      unmasked = DownloadConfig(static_variables=["lsm"])
      download.standardize(dataset, climatology, anomaly_std, unmasked).compute()

  def test_reference_period_caps_z_outside(self, opened_inputs, download_settings):
    """Outside the reference period |z| is capped at its in-period maximum."""
    configs = DownloadConfig.model_validate({**download_settings, "reference_period": ["2020-02-20", "2020-02-28"]})
    capped = download.standardize(*opened_inputs, configs).compute()
    plain = download.standardize(*opened_inputs, DownloadConfig.model_validate(download_settings)).compute()
    inside = plain["zos"].sel(time=slice(None, "2020-02-28"))
    cap = abs(inside).max()
    outside = plain["zos"].sel(time=slice("2020-02-29", None))
    xr.testing.assert_allclose(capped["zos"].sel(time=slice(None, "2020-02-28")), inside)
    xr.testing.assert_allclose(capped["zos"].sel(time=slice("2020-02-29", None)), outside.clip(-cap, cap))
    # The zero-anomaly_std point of 2020-03-01 is out of range: capped.
    assert abs(outside).max() > cap

  @pytest.mark.parametrize(
    "settings",
    [
      {"masks": {"missing_mask": ["zos"]}, "static_variables": ["lsm"]},
      {"masks": {"glorys_mask": ["missing"]}, "static_variables": ["lsm"]},
      {"static_variables": ["lsm", "missing"]},
    ],
  )
  def test_unknown_variables(self, opened_inputs, settings):
    """Masks, masked variables and static variables must exist in the dataset."""
    with pytest.raises(ValueError, match="missing"):
      download.standardize(*opened_inputs, DownloadConfig.model_validate(settings))

  def test_requires_statistics(self, opened_inputs, download_settings):
    """Time-dependent variables need a climatology and an anomaly_std."""
    dataset, climatology, anomaly_std = opened_inputs
    with pytest.raises(ValueError, match="zos"):
      download.standardize(
        dataset, climatology.drop_vars("zos"), anomaly_std, DownloadConfig.model_validate(download_settings)
      )

  @pytest.mark.parametrize(("settings", "thetao", "zos"), [(V2, 8, 15), (V3_LEXI, 2, 4)], ids=["default", "v3_lexi"])
  def test_chunks_by_shard(self, opened_inputs, download_settings, settings, thetao, zos):
    """Dask chunks are shards (whole along dimensions other than time), so that each shard is written once."""
    configs = DownloadConfig.model_validate({**download_settings, **settings})
    standardized = download.standardize(*opened_inputs, configs)
    assert standardized["thetao"].data.chunksize == (thetao, 3, 4, 5)
    assert standardized["zos"].data.chunksize == (zos, 4, 5)
    assert standardized["glorys_mask"].data.chunksize == (3, 4, 5)


@pytest.mark.parametrize(
  ("dims", "order", "expected"),
  [
    (("time", "depth", "lat", "lon"), "colexicographic", (1, 0, 2, 3)),
    (("time", "depth", "lat", "lon"), "lexicographic", None),
    (("time", "lat", "lon"), "colexicographic", None),
  ],
)
def test_subchunk_transpose(dims, order, expected):
  """The transpose codec order reverses time and depth, for colexicographic shards only."""
  variable = xr.Variable(dims, np.zeros((1,) * len(dims)))
  configs = DownloadConfig(zarr_format=3, subchunk_order=order)
  assert download._subchunk_transpose(variable, configs) == expected


@FORMATS
def test_write(opened_inputs, reference, output_path, download_settings, settings):
  """Written stores read back equal to the reference, with zarr-python and with TensorStore."""
  _write(opened_inputs, output_path, DownloadConfig.model_validate({**download_settings, **settings}))
  _assert_equal_to_reference(xr.open_zarr(output_path, consolidated=True).load(), reference)
  written = xarray_tensorstore.open_zarr(str(output_path), consolidated=True)
  _assert_equal_to_reference(xarray_tensorstore.read(written).compute(), reference)


def test_write_v2_layout(opened_inputs, output_path, download_settings):
  """Zarr v2: one chunk per timestep and level, whole static arrays, Blosc lz4."""
  _write(opened_inputs, output_path, DownloadConfig.model_validate({**download_settings, **V2}))
  metadata = json.loads((output_path / ".zmetadata").read_text())["metadata"]
  thetao, zos, mask = (metadata[f"{name}/.zarray"] for name in ("thetao", "zos", "glorys_mask"))
  assert thetao["chunks"] == [1, 1, 4, 5]
  assert zos["chunks"] == [1, 4, 5]
  assert mask["chunks"] == [3, 4, 5]
  assert metadata["lsm/.zarray"]["chunks"] == [4, 5]
  assert thetao["compressor"] == {"id": "blosc", "cname": "lz4", "clevel": 1, "shuffle": 1, "blocksize": 0}


@pytest.mark.parametrize(("settings", "filters"), [(V3_LEXI, []), (V3_COLEXI, ["transpose"])], ids=["lexi", "colexi"])
def test_write_v3_layout(opened_inputs, output_path, download_settings, settings, filters):
  """Zarr v3: shards of timesteps holding one chunk per timestep and level; transpose codec if colexicographic.

  Shards hold every level although the inputs have one chunk per day and level (shards follow the Dask chunks, which
  followed the input chunks when the inputs were opened with Dask)."""
  _write(opened_inputs, output_path, DownloadConfig.model_validate({**download_settings, **settings}))
  metadata = json.loads((output_path / "zarr.json").read_text())["consolidated_metadata"]["metadata"]
  thetao, zos = metadata["thetao"], metadata["zos"]
  assert thetao["chunk_grid"]["configuration"]["chunk_shape"] == [2, 3, 4, 5]
  assert zos["chunk_grid"]["configuration"]["chunk_shape"] == [4, 4, 5]
  assert [codec["name"] for codec in thetao["codecs"]] == [*filters, "sharding_indexed"]
  sharding = thetao["codecs"][-1]["configuration"]
  # Chunks are single timesteps and levels: the transposed chunk shape is the same.
  assert sharding["chunk_shape"] == [1, 1, 4, 5]
  assert [codec["name"] for codec in sharding["codecs"]] == ["bytes", "blosc"]
  if filters:
    assert thetao["codecs"][0]["configuration"]["order"] == [1, 0, 2, 3]


@pytest.mark.parametrize("settings", [V3_LEXI, V3_COLEXI], ids=["lexi", "colexi"])
def test_write_v3_shard_order(opened_inputs, output_path, download_settings, settings):
  """Chunks are stored in the order of the shard index: by time, then depth, or (transposed) by depth, then time."""
  _write(opened_inputs, output_path, DownloadConfig.model_validate({**download_settings, **settings}))
  shard = (output_path / "thetao" / "c" / "0" / "0" / "0" / "0").read_bytes()
  # The index is at the end of the shard: (offset, nbytes) per chunk, then a crc32c checksum.
  num_chunks = 2 * 3
  index = np.frombuffer(shard[-(16 * num_chunks + 4) : -4], dtype="<u8").reshape(-1, 2)
  assert np.all(np.diff(index[:, 0].astype(np.int64)) > 0)


def test_write_refuses_existing_output(opened_inputs, output_path, download_settings):
  """An existing store is replaced only with overwrite."""
  configs = DownloadConfig.model_validate(download_settings)
  _write(opened_inputs, output_path, configs)
  standardized = download.standardize(*opened_inputs, configs)
  with pytest.raises(FileExistsError):
    download.write(standardized, output_path, configs, get_tensorstore_context(configs.io_threads))
  download.write(standardized, output_path, configs, get_tensorstore_context(configs.io_threads), overwrite=True)


class TestCli:
  @staticmethod
  def _run(input_paths, output_path, *options):
    return CliRunner().invoke(commands.download, [*input_paths, str(output_path), "--log-level", "warning", *options])

  @FORMATS
  def test_download(self, input_paths, output_path, reference, download_settings, write_config, settings):
    """moby-dick download writes the reference, for each format."""
    config_path = write_config({**download_settings, **settings})
    result = self._run(input_paths, output_path, "--config", str(config_path))
    assert result.exit_code == 0, result.output
    written = xarray_tensorstore.open_zarr(str(output_path), consolidated=True)
    _assert_equal_to_reference(xarray_tensorstore.read(written).compute(), reference)

  def test_snapshots_in_the_attributes(self, input_paths, output_path, download_settings, write_config):
    """The store records the repositories and snapshots it was read from; tendency_std keeps them."""
    dataset_path, statistics_path = input_paths
    assert self._run(input_paths, output_path, "--config", str(write_config(download_settings))).exit_code == 0
    attrs = xr.open_zarr(output_path).attrs
    assert attrs["input_dataset"] == dataset_path
    assert attrs["input_statistics"] == statistics_path
    assert attrs["input_dataset_snapshot"] == download.read_session(dataset_path).snapshot_id
    assert attrs["input_statistics_snapshot"] == download.read_session(statistics_path).snapshot_id
    tendency_std = download.tendency_std(download.open_standardized(str(output_path), 2), TendencyStdConfig())
    assert tendency_std.attrs["input_dataset_snapshot"] == attrs["input_dataset_snapshot"]

  def test_refs(self, input_paths, output_path, download_settings, write_config):
    """--dataset-ref and --statistics-ref select the versions read (a snapshot id here)."""
    snapshots = [download.read_session(path).snapshot_id for path in input_paths]
    config = ["--config", str(write_config(download_settings))]
    result = self._run(
      input_paths, output_path, *config, "--dataset-ref", snapshots[0], "--statistics-ref", snapshots[1]
    )
    assert result.exit_code == 0, result.output
    assert xr.open_zarr(output_path).attrs["input_statistics_snapshot"] == snapshots[1]
    result = self._run(input_paths, output_path, *config, "--overwrite", "--dataset-ref", "missing")
    assert result.exit_code != 0

  def test_period(self, input_paths, output_path, reference, download_settings, write_config):
    """`period` selects the days written (inclusive); the values are those of the whole record."""
    config_path = write_config({**download_settings, "period": ["2020-02-28", "2020-03-01"]})
    assert self._run(input_paths, output_path, "--config", str(config_path)).exit_code == 0
    written = xarray_tensorstore.read(xarray_tensorstore.open_zarr(str(output_path), consolidated=True)).compute()
    expected = reference.sel(time=slice("2020-02-28", "2020-03-01"))
    assert written.sizes["time"] == 3
    _assert_equal_to_reference(written, expected)
    config_path = write_config({**download_settings, "period": ["2030-01-01", "2030-01-02"]}, "empty.toml")
    result = self._run(input_paths, output_path, "--config", str(config_path), "--overwrite")
    assert result.exit_code != 0
    assert "No timesteps" in str(result.exception)

  def test_download_without_masks_fails_on_missing_values(self, input_paths, output_path, write_config):
    """Without masks, the missing land values fail the download."""
    result = self._run(input_paths, output_path, "--config", str(write_config({"static_variables": ["lsm"]})))
    assert result.exit_code != 0
    assert "non-finite" in str(result.exception)

  def test_existing_output_requires_overwrite(self, input_paths, output_path, download_settings, write_config):
    """The CLI refuses to replace an existing store without --overwrite."""
    config = ["--config", str(write_config(download_settings))]
    assert self._run(input_paths, output_path, *config).exit_code == 0
    result = self._run(input_paths, output_path, *config)
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert self._run(input_paths, output_path, *config, "--overwrite").exit_code == 0

  def test_invalid_config(self, input_paths, output_path, tmp_path):
    """Invalid settings fail before anything is written."""
    config_path = tmp_path / "configs.toml"
    config_path.write_text('subchunk_order = "colexicographic"\n')
    result = self._run(input_paths, output_path, "--config", str(config_path))
    assert result.exit_code != 0
    assert "requires zarr_format = 3" in result.output
    assert not output_path.exists()


class TestMask:
  @pytest.mark.parametrize("level", [0, 1])
  def test_get_mask(self, opened_inputs, inputs, level):
    """The mask at a depth position is boolean (lat, lon), without depth."""
    mask = download.get_mask(opened_inputs[0], MaskDownloadConfig(level=level))
    assert mask.dtype == bool
    assert mask.dims == ("lat", "lon")
    assert "depth" not in mask.coords
    expected = inputs[0]["glorys_mask"].isel(depth=level).values.astype(bool)
    np.testing.assert_array_equal(mask.values, expected)
    np.testing.assert_array_equal(mask["lat"].values, inputs[0]["lat"].values)

  def test_rejects_time_dependent_variables(self, opened_inputs):
    """A mask must be static."""
    with pytest.raises(ValueError, match="depends on time"):
      download.get_mask(opened_inputs[0], MaskDownloadConfig(name="thetao"))

  def test_rejects_unknown_variables(self, opened_inputs):
    """The mask variable must exist."""
    with pytest.raises(ValueError, match="not in the dataset"):
      download.get_mask(opened_inputs[0], MaskDownloadConfig(name="missing"))

  def test_rejects_levels_of_variables_without_depth(self, opened_inputs):
    """Only masks with depth have levels other than 0."""
    with pytest.raises(ValueError, match="no depth dimension"):
      download.get_mask(opened_inputs[0], MaskDownloadConfig(name="deptho", level=1))

  def test_cli_writes_the_mask_read_by_training(self, mask_path, opened_inputs):
    """The store holds one boolean DataArray, which training reads as its grid (get_grid)."""
    grid = get_grid(mask_path)
    expected = download.get_mask(opened_inputs[0], MaskDownloadConfig())
    np.testing.assert_array_equal(grid.mask, expected.transpose("lat", "lon").values)
    np.testing.assert_array_equal(grid.lat, expected["lat"].values)
    np.testing.assert_array_equal(grid.lon, expected["lon"].values)
    attrs = xr.open_dataarray(mask_path, engine="zarr").attrs
    assert "moby-dick download-mask" in attrs["history"]
    assert attrs["input_dataset_snapshot"] == download.read_session(attrs["input_dataset"]).snapshot_id

  def test_cli_float_mask_with_a_nan_fill(self, inputs, tmp_path, write_repository):
    """A float sea fraction with a NaN fill (as ARCO-OCEAN v2's seafrac) gives a boolean mask of its positive points:
    the fill of the source must not become the fill of the boolean store, which would read every True as missing, and
    NaN (here on land) is not sea, although NaN casts to True."""
    sea = inputs[0]["glorys_mask"].astype(bool)
    seafrac = xr.where(sea, np.float32(0.5), np.float32(np.nan)).astype(np.float32)
    dataset = xr.Dataset({"seafrac": seafrac})
    dataset["seafrac"].encoding["_FillValue"] = np.float32(np.nan)
    write_repository(tmp_path / "dataset", {None: dataset})
    config_path = tmp_path / "mask.toml"
    config_path.write_text('name = "seafrac"\n')
    output = tmp_path / "mask"
    arguments = [str(tmp_path / "dataset"), str(output), "--config", str(config_path), "--log-level", "warning"]
    result = CliRunner().invoke(commands.download_mask, arguments)
    assert result.exit_code == 0, result.output
    mask = xr.open_dataarray(output, engine="zarr").load()
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask.values, inputs[0]["glorys_mask"].isel(depth=0).values.astype(bool))

  def test_cli_requires_overwrite(self, input_paths, tmp_path):
    """The mask CLI refuses to replace an existing store without --overwrite."""
    output = tmp_path / "mask"
    arguments = [input_paths[0], str(output), "--log-level", "warning"]
    assert CliRunner().invoke(commands.download_mask, arguments).exit_code == 0
    result = CliRunner().invoke(commands.download_mask, arguments)
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert CliRunner().invoke(commands.download_mask, [*arguments, "--overwrite"]).exit_code == 0

  def test_cli_level_from_config(self, input_paths, inputs, tmp_path):
    """The mask level and Zarr format come from the config."""
    config_path = tmp_path / "mask.toml"
    config_path.write_text("level = 1\nzarr_format = 3\n")
    output = tmp_path / "mask"
    result = CliRunner().invoke(commands.download_mask, [input_paths[0], str(output), "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    mask = xr.open_dataarray(output, engine="zarr").load()
    np.testing.assert_array_equal(mask.values, inputs[0]["glorys_mask"].isel(depth=1).values.astype(bool))


class TestTendencyStd:
  @staticmethod
  def _expected(values: np.ndarray, zero_inflated: bool = False) -> np.ndarray:
    diffs = np.diff(values.astype(np.float64), axis=0)
    squares = diffs * diffs
    if zero_inflated:
      count = (diffs != 0).sum(axis=0)
      return np.sqrt(squares.sum(axis=0) / np.maximum(count, 1)).astype(np.float32)
    return np.sqrt(np.mean(squares, axis=0)).astype(np.float32)

  @pytest.fixture
  def standardized(self, standardized_path) -> xr.Dataset:
    return download.open_standardized(standardized_path, 2)

  def test_matches_the_reference(self, standardized):
    """The standardization (or tendency_std) equals the direct computation of the rules."""
    result = download.tendency_std(standardized, TendencyStdConfig(time_chunk=4)).compute()
    assert set(result.data_vars) == {"thetao", "zos"}
    for name, values in result.data_vars.items():
      assert values.dtype == np.float32
      assert "time" not in values.dims
      source = xarray_tensorstore.read(standardized[name]).values
      np.testing.assert_allclose(values.values, self._expected(source), rtol=1e-6, err_msg=name)
    # Below the first level, the land point is 0 in the store at all times: constant, 0 here.
    assert result["thetao"].isel(depth=1, lat=0, lon=0) == 0

  def test_zero_inflated(self):
    """Only the non-zero differences count; a series that never changes has 0."""
    values = np.zeros((10, 2, 1), dtype=np.float32)
    values[4:6, 0, 0] = [0.5, 2.0]
    store = xr.Dataset({"siconc": (("time", "lat", "lon"), values)}, coords={"time": np.arange(10)})
    configs = TendencyStdConfig(zero_inflated=["siconc"])
    result = download.tendency_std(store, configs).compute()["siconc"].values
    diffs = np.array([0.5, 1.5, -2.0])
    np.testing.assert_allclose(result[0, 0], np.sqrt(np.mean(diffs**2)), rtol=1e-6)
    assert result[1, 0] == 0
    plain = download.tendency_std(store, TendencyStdConfig()).compute()["siconc"].values
    np.testing.assert_allclose(plain[0, 0], np.sqrt(np.sum(diffs**2) / 9), rtol=1e-6)
    with pytest.raises(ValueError, match="sithick"):
      download.tendency_std(store, TendencyStdConfig(zero_inflated=["sithick"]))

  def test_variables(self, standardized):
    """A subset of time-dependent variables can be computed; static ones are rejected."""
    result = download.tendency_std(standardized, TendencyStdConfig(variables=["zos"]))
    assert list(result.data_vars) == ["zos"]
    with pytest.raises(ValueError, match="deptho"):
      download.tendency_std(standardized, TendencyStdConfig(variables=["zos", "deptho"]))

  def test_attributes(self, standardized):
    """Configured attributes and the history are written."""
    result = download.tendency_std(standardized, TendencyStdConfig(attrs={"title": "Tendencies"}))
    assert result.attrs["title"] == "Tendencies"
    assert "moby-dick compute-tendency-std" in result.attrs["history"]
    assert "moby-dick download" in result.attrs["history"]

  def test_cli(self, standardized_path, standardized, tmp_path):
    """The store has one chunk per depth level (stores.get_tendency_std reads it: test_data_stores.py)."""
    output = tmp_path / "tendency_std"
    arguments = [standardized_path, str(output), "--log-level", "warning"]
    result = CliRunner().invoke(commands.compute_tendency_std, arguments)
    assert result.exit_code == 0, result.output
    metadata = json.loads((output / ".zmetadata").read_text())["metadata"]
    assert metadata["thetao/.zarray"]["chunks"] == [1, 4, 5]
    written = xr.open_zarr(output).load()
    expected = self._expected(xarray_tensorstore.read(standardized["thetao"]).values)
    np.testing.assert_allclose(written["thetao"].values, expected, rtol=1e-6)
    assert CliRunner().invoke(commands.compute_tendency_std, arguments).exit_code != 0
