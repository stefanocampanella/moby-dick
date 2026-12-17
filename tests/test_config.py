# SPDX-FileCopyrightText: 2025 Stefano Campanella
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
"""Tests of reading the TOML settings of a command (mobydick.config)."""

import click
import pytest
from pydantic import BaseModel, ConfigDict

from mobydick.config import DATA_DIR_KEY, DataPath, get_data_dir, read_configs


class _Schema(BaseModel):
  model_config = ConfigDict(extra="forbid")
  name: str
  steps: int = 1


class _Inputs(BaseModel):
  model_config = ConfigDict(extra="forbid")
  relative: DataPath
  absolute: DataPath
  url: DataPath = "s3://bucket/store"


def test_read_configs(tmp_path):
  """A TOML file is read as a dict, and validated against a schema if given."""
  path = tmp_path / "config.toml"
  path.write_text('name = "a"\nsteps = 2\n')
  assert read_configs(path) == {"name": "a", "steps": 2}
  assert read_configs(path, schema=_Schema) == _Schema(name="a", steps=2)


@pytest.mark.parametrize("content", ['name = "a"\nunknown = 1\n', "name = \n", None], ids=["schema", "toml", "missing"])
def test_invalid_configs_are_click_errors(tmp_path, content):
  """Validation errors, invalid TOML and missing files are reported as CLI errors naming the file."""
  path = tmp_path / "config.toml"
  if content is not None:
    path.write_text(content)
  with pytest.raises(click.ClickException, match="Invalid configuration in"):
    read_configs(path, schema=_Schema)


def test_data_paths_are_joined_to_the_data_directory(tmp_path, data_dir):
  """Relative input paths of the settings are joined to the data directory, and absolute ones and URLs (read by
  xarray through fsspec) kept, so that settings files work wherever the data are; validated by hand, without a data
  directory, a path stays as it is."""
  path = tmp_path / "config.toml"
  path.write_text('relative = "geometry/mesh.zarr"\nabsolute = "/srv/mask"\nurl = "s3://bucket/tendency_std"\n')
  expected = _Inputs(
    relative=str(data_dir / "geometry/mesh.zarr"), absolute="/srv/mask", url="s3://bucket/tendency_std"
  )
  assert read_configs(path, schema=_Inputs) == expected
  assert _Inputs.model_validate({"relative": "a", "absolute": "/b"}) == _Inputs(relative="a", absolute="/b")


def test_data_directory_precedence(tmp_path, monkeypatch):
  """The data directory is the moby-dick group's --data-dir, or else MOBYDICK_DATA_DIR (a command run on its own), or
  else the current directory; always absolute, so that a relative one does not depend on later directory changes."""
  monkeypatch.chdir(tmp_path)
  monkeypatch.delenv("MOBYDICK_DATA_DIR", raising=False)
  assert get_data_dir() == tmp_path
  monkeypatch.setenv("MOBYDICK_DATA_DIR", "environment")
  assert get_data_dir() == tmp_path / "environment"
  with click.Context(click.Command("command")) as context:
    assert get_data_dir() == tmp_path / "environment"
    context.meta[DATA_DIR_KEY] = "option"
    assert get_data_dir() == tmp_path / "option"
