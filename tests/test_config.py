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

from mobydick.config import read_configs


class _Schema(BaseModel):
  model_config = ConfigDict(extra="forbid")
  name: str
  steps: int = 1


def test_read_configs(tmp_path):
  """A TOML file is read as a dict, updated with injected keys, and validated against a schema if given."""
  path = tmp_path / "config.toml"
  path.write_text('name = "a"\nsteps = 2\n')
  assert read_configs(path) == {"name": "a", "steps": 2}
  assert read_configs(path, schema=_Schema, inject={"steps": 3}) == _Schema(name="a", steps=3)


@pytest.mark.parametrize("content", ['name = "a"\nunknown = 1\n', "name = \n", None], ids=["schema", "toml", "missing"])
def test_invalid_configs_are_click_errors(tmp_path, content):
  """Validation errors, invalid TOML and missing files are reported as CLI errors naming the file."""
  path = tmp_path / "config.toml"
  if content is not None:
    path.write_text(content)
  with pytest.raises(click.ClickException, match="Invalid configuration in"):
    read_configs(path, schema=_Schema)
