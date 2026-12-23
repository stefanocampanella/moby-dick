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
"""Tests of the training store (mobydick.data.training_store): anomalies and raw fields, precipitation, the masks, the
static fields and the radiation at the top of the atmosphere, against `reference` of conftest.py, computed directly."""

import json
import os
import pathlib
import subprocess
import sys

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner

from mobydick.data import climatology as climatology_module
from mobydick.data import commands, windows
from mobydick.data.climatology import evaluate
from mobydick.data.config import ToaConfig, TrainingStoreConfig
from mobydick.data.source import open_store
from mobydick.data.training_store import _anomalies, make_training_store

SRC = pathlib.Path(__file__).parents[1] / "src"
LAND_COLUMN = (3, 4)
TIME_DEPENDENT = ["thetao", "zos", "tp", "ssrd"]


@pytest.fixture
def dataset(local_copy_path) -> xr.Dataset:
  return open_store(local_copy_path, 2)


@pytest.fixture
def climatology(climatology_path) -> xr.Dataset:
  return open_store(climatology_path, 2)


def _make(dataset, climatology, settings, **update) -> xr.Dataset:
  return make_training_store(dataset, climatology, TrainingStoreConfig.model_validate({**settings, **update})).compute()


def test_matches_the_reference(training_store_path, reference):
  """The store holds the anomalies, the features of precipitation, the static fields and the radiation, as computed
  directly from the rules, in float32, with every coordinate of the dataset."""
  store = open_store(training_store_path, 2)
  assert set(store.data_vars) == set(reference.data_vars)
  for name, values in reference.data_vars.items():
    assert store[name].dtype == np.float32 and store[name].dims == values.dims, name
    scale = max(1.0, float(abs(values).max()))
    np.testing.assert_allclose(store[name].values, values.values, atol=2e-6 * scale, err_msg=str(name))
  assert {"lat_bnds", "lon_bnds", "depth_bnds"} <= set(store.coords)


@pytest.mark.parametrize("anomalies", [[], ["zos"], ["thetao", "tp"]])
def test_raw_fields(dataset, climatology, store_settings, reference, anomalies):
  """Variables not among `anomalies` are the dataset's own values, bit for bit, 0 outside the sea; the others are the
  anomalies. The variables are the same whatever the list, so that a model can be trained on either store with the
  same settings."""
  store = _make(dataset, climatology, store_settings, anomalies=anomalies)
  assert set(store.data_vars) == set(reference.data_vars)
  sea = {"thetao": dataset["seafrac"].values > 0, "zos": dataset["seafrac"].values[0] > 0, "ssrd": True}
  for name in ("thetao", "zos", "ssrd"):
    if name in anomalies:
      np.testing.assert_allclose(store[name].values, reference[name].values, atol=2e-6)
    else:
      expected = np.where(sea[name], dataset[name].values.astype(np.float32), 0.0)
      np.testing.assert_array_equal(store[name].values, expected)
  assert store.attrs["anomalies"] == anomalies


def test_dataset_is_climatology_plus_anomalies(dataset, climatology, store_settings):
  """Adding the normals back to the anomalies gives the dataset: predictions of a model of anomalies can be turned into
  fields without the store."""
  store = _make(dataset, climatology, store_settings)
  for name in ("thetao", "zos"):
    fields = store[name] + evaluate(climatology, name, dataset["time"])
    sea = np.isfinite(dataset[name].values)
    np.testing.assert_allclose(fields.values[sea], dataset[name].values[sea], rtol=1e-6)


def test_anomalies_of_a_large_field_keep_its_precision():
  """Anomalies of 1e-4 around 34.7 psu, as those of deep salinity, are right to the resolution of the values in float32
  (4e-6), although they are computed in float32."""
  time = xr.DataArray(pd.date_range("2018-01-01", periods=400), dims="time")
  names = climatology_module.coefficient_names(4)
  coefficients = np.array([34.7, 1e-4, *([5e-5] * 8)], np.float32)
  normals = xr.Dataset(
    {"so": (("coefficient", "lat"), coefficients[:, None])}, {"coefficient": names}, {"epoch": "2006-01-01"}
  )
  anomalies = 1e-4 * np.sin(np.arange(400.0))[:, None]
  exact = climatology_module.climatology_basis(normals, time).values @ coefficients[:, None].astype(np.float64)
  values = xr.DataArray((exact + anomalies).astype(np.float32), dims=("time", "lat"), coords={"time": time}, name="so")
  computed = _anomalies(values.chunk(time=100), normals)
  assert computed.dtype == np.float32
  np.testing.assert_allclose(computed.values, anomalies, atol=4e-6)


def test_precipitation_features(dataset, climatology, store_settings):
  """Raw precipitation has the same two features without their climatology: the wet-day indicator, 0 or 1, and the
  logarithm of the amount in mm, 0 on dry days. As anomalies, the amount is 0 on dry days too, and the features are the
  raw ones minus a statistic that depends on the cell and the day of the year only."""
  raw_store = _make(dataset, climatology, store_settings, anomalies=[])
  store = _make(dataset, climatology, store_settings)
  tp = dataset["tp"].values
  wet = tp >= 0.001
  assert wet.any() and (~wet & (tp > 0)).any()
  np.testing.assert_array_equal(raw_store["tp_wet"].values, wet)
  np.testing.assert_allclose(raw_store["tp"].values[wet], np.log(tp[wet] / 0.001), rtol=1e-5, atol=1e-6)
  assert not raw_store["tp"].values[~wet].any() and not store["tp"].values[~wet].any()
  # February 28 and 29 share a day of the climatology.
  days = pd.to_datetime(dataset["time"].values)
  first, second = days.get_loc(pd.Timestamp("2020-02-28")), days.get_loc(pd.Timestamp("2020-02-29"))
  offsets = raw_store["tp_wet"].values - store["tp_wet"].values
  np.testing.assert_allclose(offsets[first], offsets[second], atol=1e-6)
  assert (offsets >= 0).all() and (offsets <= 1).all()


def test_zero_outside_the_sea(training_store_path, raw):
  """Values outside the sea are 0, on the land column and below the bottom, for the masked variables only."""
  store = open_store(training_store_path, 2)
  assert not store["thetao"].values[(slice(None), slice(None), *LAND_COLUMN)].any()
  assert not store["zos"].values[(slice(None), *LAND_COLUMN)].any()
  assert not store["thetao"].values[:, 1:, 0, 0].any() and store["thetao"].values[:, 0, 0, 0].any()
  assert store["ssrd"].values[(slice(None), *LAND_COLUMN)].any()


def test_missing_values_in_the_sea_fail(dataset, climatology, store_settings):
  """Missing values where the mask says sea, or in a variable without a mask, precipitation included (a comparison with
  NaN would make them dry days), are errors."""
  for name, point in (("zos", (3, 0, 1)), ("ssrd", (3, 0, 1)), ("tp", (3, 0, 1))):
    broken = dataset.load().copy(deep=True)
    broken[name][point] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
      _make(broken, climatology, store_settings)


@pytest.mark.parametrize(
  ("update", "message"),
  [
    ({"anomalies": ["waves"]}, "Not time-dependent"),
    ({"anomalies": ["lsm"]}, "Not time-dependent"),
    ({"unnormalized": ["zos"]}, "Not static"),
    ({"masks": {"seafrac": ["waves"]}}, "not in the dataset"),
    ({"masks": {"waves": ["zos"]}}, "not in the dataset"),
    ({"toa": {"name": "zos"}}, "already in the dataset"),
  ],
)
def test_invalid_requests(dataset, climatology, store_settings, update, message):
  """Settings that name variables the dataset lacks, or of the wrong kind, are errors."""
  with pytest.raises(ValueError, match=message):
    _make(dataset, climatology, store_settings, **update)


def test_climatology_of_other_data_fails(dataset, climatology, store_settings):
  """A climatology of another snapshot of the dataset, or without a variable, is an error; raw fields need none."""
  with pytest.raises(ValueError, match="different snapshots"):
    _make(dataset, climatology.assign_attrs(input_dataset_snapshot="other"), store_settings)
  with pytest.raises(ValueError, match="without a climatology"):
    _make(dataset, climatology.drop_vars("ssrd"), store_settings)
  _make(dataset, climatology.drop_vars("ssrd"), store_settings, anomalies=["zos"])


def test_static_variables(training_store_path, raw):
  """Static fields are min-max normalized over the sea where they are masked, those listed written as they are."""
  store = open_store(training_store_path, 2)
  deptho = raw["deptho"].values
  sea = raw["seafrac"].values[0] > 0
  expected = np.where(sea, (deptho - deptho[sea].min()) / (deptho[sea].max() - deptho[sea].min()), 0.0)
  np.testing.assert_allclose(store["deptho"].values, expected, atol=1e-6)
  assert store["lsm"].values.min() == 0 and store["lsm"].values.max() == 1
  for name in ("seafrac", "areacello", "volcello"):
    np.testing.assert_array_equal(store[name].values, raw[name].values.astype(np.float32))


def test_toa_at_an_equinox():
  """The TOA radiation is the sum over the day after each timestamp: at an equinox, on the equator, S0/pi times a day
  (0.318 of the daily sum of the total solar irradiance), and near 0 at the poles."""
  toa = windows.toa_incident_solar_radiation(
    np.array(["2021-03-20"], dtype="datetime64[ns]"), np.array([-90.0, 0.0, 90.0]), np.array([0.0, 180.0]), ToaConfig()
  )
  np.testing.assert_allclose(toa[0, 1], 1 / np.pi, rtol=0.02)
  assert toa[0, [0, 2]].max() < 0.01


def test_attributes(training_store_path, climatology):
  """The store says what it was made of: the snapshot, its settings and those of the climatology, with its epoch, so
  that a prediction can be turned back into fields years later."""
  attrs = open_store(training_store_path, 2).attrs
  assert attrs["input_dataset_snapshot"] == climatology.attrs["input_dataset_snapshot"]
  assert attrs["climatology_epoch"] == climatology.attrs["epoch"]
  assert json.loads(attrs["climatology_settings"])["trend"] == ["zos"]
  assert json.loads(attrs["settings"])["masks"] == {"seafrac": ["thetao", "zos", "deptho"]}
  assert set(attrs["anomalies"]) == set(TIME_DEPENDENT)
  assert "make-training-store" in attrs["history"]


def test_blocks_do_not_matter(dataset, climatology, store_settings):
  """Shards smaller than the record, so that the normals are computed block by block, give the same values."""
  whole = _make(dataset, climatology, store_settings)
  with dask.config.set(scheduler="threads", num_workers=3):
    blocks = _make(dataset, climatology, store_settings, time_shard=4, depth_time_shard=2)
  for name in whole.data_vars:
    np.testing.assert_array_equal(whole[name].values, blocks[name].values, err_msg=str(name))


def test_command_computes_on_the_cpu(local_copy_path, climatology_path, tmp_path, store_settings, write_config):
  """The command computes the TOA radiation with JAX on the CPU even where the environment selects a GPU platform that
  cannot start (JAX_PLATFORMS=cuda, as on the cluster, in a container without GPUs). In a fresh interpreter, as this one
  has initialized its backends."""
  code = "from mobydick.cli import cli; cli()"
  arguments = ["make-training-store", local_copy_path, climatology_path, str(tmp_path / "store.zarr")]
  arguments += ["--config", str(write_config(store_settings)), "--log-level", "warning"]
  environment = {**os.environ, "JAX_PLATFORMS": "cuda", "MOBYDICK_NO_BANNER": "1", "PYTHONPATH": str(SRC)}
  result = subprocess.run(
    [sys.executable, "-c", code, *arguments], capture_output=True, text=True, env=environment, check=False
  )
  assert result.returncode == 0, result.stderr


def test_existing_output_requires_overwrite(local_copy_path, climatology_path, training_store_path):
  """An existing store is not replaced without --overwrite."""
  result = CliRunner().invoke(commands.make_training_store, [local_copy_path, climatology_path, training_store_path])
  assert result.exit_code != 0 and "--overwrite" in result.output
