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
"""Tests of the settings of the preprocessing commands (download_config.py) and of the shipped configs."""

import datetime
import pathlib

import click
import pydantic
import pytest

from mobydick.config import read_configs
from mobydick.data.config import (
  ClimatologyConfig,
  DownloadConfig,
  GrainDatasetConfig,
  MaskConfig,
  StandardizeConfig,
  TendencyStdConfig,
  ToaConfig,
)

CONFIG_DIR = pathlib.Path(__file__).parents[1] / "configs" / "data"


def test_defaults():
  """Defaults: every variable, shards of 256 and 8 timesteps, Blosc lz4 level 1 with byte shuffle, no encodings
  besides the z-scores and no TOA radiation (whose settings default to the reference daily sum as the scale)."""
  configs = StandardizeConfig()
  assert configs.variables is None and configs.unnormalized == []
  assert configs.hurdle == {} and configs.zero_below_climatology == {} and configs.toa is None
  assert (configs.probability_group, configs.wet_day_probability) == ("probability", "wet_day")
  assert ToaConfig().name == "toa_incident_solar_radiation" and ToaConfig().scale == 1361.0 * 86400.0
  assert (configs.time_shard, configs.depth_time_shard) == (256, 8)
  assert (configs.compressor.cname, configs.compressor.clevel, configs.compressor.shuffle) == ("lz4", 1, "shuffle")


@pytest.mark.parametrize(
  "settings",
  [
    {"zarr_format": 3},
    {"subchunk_order": "lexicographic"},
    {"static_variables": ["z"]},
    {"time_shard": 0},
    {"io_threads": -1},
    {"compressor": {"cname": "gzip"}},
    {"compressor": {"clevel": 10}},
    {"storage_options": {"anon": True}},
    {"reference_period": ["1993-01-01", "2023-12-31"]},
    {"hurdle": {"tp": 0.0}},
    {"toa": {"scale": 0}},
    {"toa": {"integration_period": "1h"}},
  ],
)
def test_invalid_settings(settings):
  """Out-of-range or unknown settings are rejected, those of the removed Zarr v2 and colexicographic layouts, of
  static_variables and of the cap outside the reference period included."""
  with pytest.raises(pydantic.ValidationError):
    StandardizeConfig.model_validate(settings)


def test_shipped_config_is_valid():
  """The shipped store config (one layout) validates: the ocean variables masked by the sea fraction, no sea ice,
  the geometry written as it is."""
  configs = read_configs(CONFIG_DIR / "standardize.toml", schema=StandardizeConfig)
  assert configs.variables is not None
  assert not {"siconc", "sivol", "usic", "vsic"} & set(configs.variables)
  assert configs.masks == {"seafrac": ["thetao", "so", "uo", "vo", "zos", "deptho"]}
  assert configs.unnormalized == ["seafrac", "areacello", "volcello"]
  assert configs.equal_tolerance == 4.0
  assert configs.hurdle == {"tp": 0.001} and configs.zero_below_climatology == {"ssrd": 1.0e4}
  assert configs.toa == ToaConfig()


@pytest.mark.parametrize(
  ("settings", "message"),
  [
    ({"masks": {"a_mask": ["x"], "b_mask": ["x"]}}, "more than one mask"),
    ({"masks": {"a_mask": ["b_mask"], "b_mask": ["x"]}}, "cannot mask each other"),
    ({"period": ["2023-12-31", "1993-01-01"]}, "start before it ends"),
    ({"equal_tolerance": 0}, "greater than 0"),
    ({"variables": ["zos"], "masks": {"seafrac": ["zos"]}}, "among the variables"),
    ({"variables": ["zos", "seafrac"], "masks": {"seafrac": ["zos", "thetao"]}}, "among the variables"),
    ({"variables": ["zos"], "unnormalized": ["areacello"]}, "among the variables"),
    ({"variables": ["zos"], "hurdle": {"tp": 0.001}}, "among the variables"),
    ({"variables": ["zos"], "zero_below_climatology": {"ssrd": 1.0e4}}, "among the variables"),
    ({"hurdle": {"tp": 0.001, "cp": 0.001}}, "at most one"),
    ({"hurdle": {"tp": 0.001}, "zero_below_climatology": {"tp": 1.0}}, "neither unnormalized"),
    ({"hurdle": {"lsm": 0.5}, "unnormalized": ["lsm"]}, "neither unnormalized"),
  ],
)
def test_invalid_mask_and_tolerance_settings(settings, message):
  """Overlapping masks, an inverted period, a zero tolerance, variables of the masks or encodings left out of `variables`, more than one
  hurdle variable (there is one wet-day probability) and a hurdle variable with another rule are rejected."""
  with pytest.raises(pydantic.ValidationError, match=message):
    StandardizeConfig.model_validate(settings)


def test_invalid_toml_is_a_click_error(tmp_path):
  """Invalid settings in a TOML file are reported as a CLI error."""
  path = tmp_path / "invalid.toml"
  path.write_text("time_shard = 0\n")
  with pytest.raises(click.ClickException, match="time_shard"):
    read_configs(path, schema=StandardizeConfig)


def test_download_settings():
  """The local copy takes everything by default; an inverted period and unknown keys are rejected."""
  configs = DownloadConfig()
  assert configs.variables is None and configs.period is None
  assert (configs.time_shard, configs.depth_time_shard) == (256, 8)
  for settings in ({"period": ["2023-12-31", "1993-01-01"]}, {"masks": {}}, {"io_threads": 0}):
    with pytest.raises(pydantic.ValidationError):
      DownloadConfig.model_validate(settings)


def test_shipped_download_config_is_valid():
  """The shipped local copy has the variables of the standardized store, no sea ice, over the whole record."""
  configs = read_configs(CONFIG_DIR / "dataset.toml", schema=DownloadConfig)
  standardized = read_configs(CONFIG_DIR / "standardize.toml", schema=StandardizeConfig)
  assert configs.variables == standardized.variables and configs.period is None


def test_shipped_climatology_config_is_valid():
  """The shipped climatology is fitted over the training years of the training configs, with a trend for every variable
  of the copy that varies in time but the currents and precipitation."""
  configs = read_configs(CONFIG_DIR / "climatology.toml", schema=ClimatologyConfig)
  training = read_configs(CONFIG_DIR.parent / "training" / "production_run.toml")
  assert configs.period is not None and configs.period[1] == training["grain_dataset"]["train_end"]
  variables = read_configs(CONFIG_DIR / "dataset.toml", schema=DownloadConfig).variables
  assert variables is not None and set(configs.trend) <= set(variables)
  assert not {"uo", "vo", "tp"} & set(configs.trend)
  assert configs.precipitation is not None and configs.harmonics == 4


@pytest.mark.parametrize(
  "settings",
  [
    {"harmonics": -1},
    {"period": ["2019-06-30", "1993-01-01"]},
    {"trend": ["tp"], "precipitation": {"variable": "tp"}},
    {"precipitation": {"window": 28}},
    {"precipitation": {"prior_days": 0}},
    {"precipitation": {"threshold": 0}},
  ],
)
def test_invalid_climatology_settings(settings):
  """A negative number of harmonics, an inverted period, a trend of precipitation, an even window (it has no centre) and
  no prior (a cell never wet would have no mean) are rejected."""
  with pytest.raises(pydantic.ValidationError):
    ClimatologyConfig.model_validate(settings)


def test_mask_defaults():
  """Mask defaults: the sea fraction at the first level."""
  configs = MaskConfig()
  assert (configs.name, configs.level) == ("seafrac", 0)


@pytest.mark.parametrize("settings", [{"level": -1}, {"zarr_format": 2}, {"levels": [0]}, {"compressor": {}}])
def test_invalid_mask_settings(settings):
  """Invalid mask settings are rejected."""
  with pytest.raises(pydantic.ValidationError):
    MaskConfig.model_validate(settings)


def test_shipped_mask_config_is_valid():
  """The shipped mask config validates."""
  configs = read_configs(CONFIG_DIR / "mask.toml", schema=MaskConfig)
  assert (configs.name, configs.level) == ("seafrac", 0)


def test_shipped_tendency_std_config_is_valid():
  """The shipped tendency_std config validates: the five targets over the training years of the training configs."""
  configs = read_configs(CONFIG_DIR / "tendency_std.toml", schema=TendencyStdConfig)
  assert configs.variables == ["zos", "thetao", "so", "uo", "vo"]
  assert configs.period == (datetime.date(1993, 1, 1), datetime.date(2019, 6, 30))
  training = read_configs(CONFIG_DIR.parent / "training" / "production_run.toml")
  assert configs.period[1] == training["grain_dataset"]["train_end"]
  assert configs.variables == training["task"]["target_variables"]
  assert "title" in configs.attrs


@pytest.mark.parametrize(
  "settings",
  [
    {"time_chunk": 0},
    {"attrs": {"title": 1}},
    {"subchunk_order": "lexicographic"},
    {"zero_inflated": ["siconc"]},
    {"period": ["2019-06-30", "1993-01-01"]},
  ],
)
def test_invalid_tendency_std_settings(settings):
  """Invalid tendency_std settings are rejected (zero_inflated was removed with sea ice; a period must not be
  inverted)."""
  with pytest.raises(pydantic.ValidationError):
    TendencyStdConfig.model_validate(settings)


@pytest.mark.parametrize(
  ("settings", "valid"),
  [
    ({"train_end": "2019-06-30", "validation_end": "2023-12-31"}, True),
    ({"train_end": "2019-06-30"}, True),
    ({"train_end": "2019-06-30", "validation_end": "2019-06-30"}, False),
    ({"split_date": "2019-06-30"}, False),
  ],
)
def test_split_settings(settings, valid):
  """Training ends at train_end and validation at validation_end (optional), after it; split_date is gone."""
  settings = {"target_lead_times": "1D", **settings}
  if valid:
    configs = GrainDatasetConfig.model_validate(settings)
    assert configs.train_end == datetime.date(2019, 6, 30)
  else:
    with pytest.raises(pydantic.ValidationError):
      GrainDatasetConfig.model_validate(settings)
