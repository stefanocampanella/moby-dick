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

from mobydick.config import DATA_DIR_KEY, DataPath, apply_overrides, get_data_dir, read_configs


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


@pytest.mark.parametrize(
  ("override", "expected"),
  [
    ("steps=8", {"steps": 8}),
    ("name=seafrac", {"name": "seafrac"}),
    ('name="a b"', {"name": "a b"}),
    ("rate = 1e-3", {"rate": 1e-3}),
    ('variables=["zos", "tp"]', {"variables": ["zos", "tp"]}),
    ("variables=[]", {"variables": []}),
    ("model.gnn_msg_steps=16", {"model": {"latent_size": 4, "gnn_msg_steps": 16}}),
    ("policy.bfloat16=false", {"policy": {"bfloat16": False}}),
    ("path=s3://bucket/a=b", {"path": "s3://bucket/a=b"}),
  ],
)
def test_overrides(override, expected):
  """--set replaces a setting with a TOML value, or with the text itself if it is none; dotted keys reach into tables
  (keeping their other keys) and make missing ones; the settings given are not modified."""
  settings = {"name": "a", "model": {"latent_size": 4}}
  assert apply_overrides(settings, [override]) == {**settings, **expected}
  assert settings == {"name": "a", "model": {"latent_size": 4}}


def test_overrides_apply_in_order():
  """The last of two overrides of the same key wins."""
  assert apply_overrides({}, ["steps=1", "steps=2"]) == {"steps": 2}


@pytest.mark.parametrize("override", ["steps", "=1", "model..x=1", "name.x=1", "rate=.001", "rate=1.e-3", "flag=True"])
def test_malformed_overrides_are_click_errors(override):
  """An override without a value or a key, or into a setting that is no table, is reported, and so is a number or a
  boolean that TOML does not know: as text, it would reach the settings that accept any value (an optimizer's)."""
  with pytest.raises(click.ClickException, match="--set"):
    apply_overrides({"name": "a"}, [override])


def test_overrides_are_validated(tmp_path):
  """Overrides are validated with the rest of the settings, with a file or without one: a misspelt key or a value of the
  wrong type fails, naming the override."""
  path = tmp_path / "config.toml"
  path.write_text('name = "a"\n')
  assert read_configs(path, schema=_Schema, overrides=["steps=3"]) == _Schema(name="a", steps=3)
  assert read_configs(None, schema=_Schema, overrides=["name=b"]) == _Schema(name="b")
  for override in ("step=3", "steps=many"):
    with pytest.raises(click.ClickException, match=f"--set {override}"):
      read_configs(path, schema=_Schema, overrides=[override])
