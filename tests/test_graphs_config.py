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
"""Tests of the settings of the graphs and of moby-dick make-icosahedral-mesh (mobydick.graphs.config)."""

import pathlib

import pytest

from mobydick.config import read_configs
from mobydick.graphs.config import IcosahedralMeshConfig

MESH_CONFIGS = pathlib.Path(__file__).parents[1] / "configs" / "mesh"


@pytest.mark.parametrize("path", sorted(MESH_CONFIGS.glob("icosahedral_*.toml")), ids=lambda path: path.name)
def test_shipped_icosahedral_configs_are_valid(path, data_dir):
  """Every shipped icosahedral mesh config validates, and its name and description give its number of refinements;
  the mask is in the data directory."""
  configs = read_configs(path, schema=IcosahedralMeshConfig)
  assert configs.splits == int(path.stem.removeprefix("icosahedral_"))
  assert f"refined {configs.splits} times" in " ".join(configs.description.split())
  assert configs.license
  assert configs.graph.mask == str(data_dir / "mask") and configs.graph.radius_query_fraction_edge_length == 0.6
