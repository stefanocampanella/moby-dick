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

import pathlib

import click
import pydantic
import pytest

from mobydick.config import read_configs
from mobydick.data.config import DownloadConfig, MaskDownloadConfig, TendencyStdConfig, ToaConfig

CONFIG_DIR = pathlib.Path(__file__).parents[1] / "configs" / "download"


def test_defaults():
  """Defaults: every variable, shards of 256 and 8 timesteps, Blosc lz4 level 1 with byte shuffle, no encodings
  besides the z-scores and no TOA radiation (whose settings default to the reference daily sum as the scale)."""
  configs = DownloadConfig()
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
    {"hurdle": {"tp": 0.0}},
    {"toa": {"scale": 0}},
    {"toa": {"integration_period": "1h"}},
  ],
)
def test_invalid_settings(settings):
  """Out-of-range or unknown settings are rejected, those of the removed Zarr v2 and colexicographic layouts and of
  static_variables included."""
  with pytest.raises(pydantic.ValidationError):
    DownloadConfig.model_validate(settings)


def test_shipped_config_is_valid():
  """The shipped store config (one layout) validates: the ocean variables masked by the sea fraction, no sea ice,
  the geometry written as it is."""
  assert [path.stem for path in sorted(CONFIG_DIR.glob("zarr_*.toml"))] == ["zarr_v3_lexi"]
  configs = read_configs(CONFIG_DIR / "zarr_v3_lexi.toml", schema=DownloadConfig)
  assert configs.variables is not None
  assert not {"siconc", "sivol", "usic", "vsic"} & set(configs.variables)
  assert configs.masks == {"seafrac": ["thetao", "so", "uo", "vo", "zos", "deptho"]}
  assert configs.unnormalized == ["seafrac", "areacello", "volcello"]
  assert configs.equal_tolerance == 4.0 and configs.reference_period is None
  assert configs.hurdle == {"tp": 0.001} and configs.zero_below_climatology == {"ssrd": 1.0e4}
  assert configs.toa == ToaConfig()


@pytest.mark.parametrize(
  ("settings", "message"),
  [
    ({"masks": {"a_mask": ["x"], "b_mask": ["x"]}}, "more than one mask"),
    ({"masks": {"a_mask": ["b_mask"], "b_mask": ["x"]}}, "cannot mask each other"),
    ({"reference_period": ["2023-12-31", "1993-01-01"]}, "start before it ends"),
    ({"period": ["2023-12-31", "1993-01-01"]}, "start before it ends"),
    ({"period": ["2024-01-01", "2024-12-31"], "reference_period": ["1993-01-01", "2023-12-31"]}, "both be set"),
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
  """Overlapping masks, inverted periods, a period with a reference period (whose cap would be taken over the
  period's days only), a zero tolerance, variables of the masks or encodings left out of `variables`, more than one
  hurdle variable (there is one wet-day probability) and a hurdle variable with another rule are rejected."""
  with pytest.raises(pydantic.ValidationError, match=message):
    DownloadConfig.model_validate(settings)


def test_invalid_toml_is_a_click_error(tmp_path):
  """Invalid settings in a TOML file are reported as a CLI error."""
  path = tmp_path / "invalid.toml"
  path.write_text("time_shard = 0\n")
  with pytest.raises(click.ClickException, match="time_shard"):
    read_configs(path, schema=DownloadConfig)


def test_mask_defaults():
  """Mask defaults: the sea fraction at the first level, Zarr v2."""
  configs = MaskDownloadConfig()
  assert (configs.name, configs.level, configs.zarr_format) == ("seafrac", 0, 2)


@pytest.mark.parametrize("settings", [{"level": -1}, {"zarr_format": 4}, {"levels": [0]}, {"compressor": {}}])
def test_invalid_mask_settings(settings):
  """Invalid mask settings are rejected."""
  with pytest.raises(pydantic.ValidationError):
    MaskDownloadConfig.model_validate(settings)


def test_shipped_mask_config_is_valid():
  """The shipped mask config validates."""
  configs = read_configs(CONFIG_DIR / "mask.toml", schema=MaskDownloadConfig)
  assert (configs.name, configs.level) == ("seafrac", 0)


def test_shipped_tendency_std_config_is_valid():
  """The shipped tendency_std config validates."""
  configs = read_configs(CONFIG_DIR / "tendency_std.toml", schema=TendencyStdConfig)
  assert configs.variables is None
  assert "title" in configs.attrs


@pytest.mark.parametrize(
  "settings",
  [{"time_chunk": 0}, {"attrs": {"title": 1}}, {"subchunk_order": "lexicographic"}, {"zero_inflated": ["siconc"]}],
)
def test_invalid_tendency_std_settings(settings):
  """Invalid tendency_std settings are rejected (zero_inflated was removed with sea ice)."""
  with pytest.raises(pydantic.ValidationError):
    TendencyStdConfig.model_validate(settings)
