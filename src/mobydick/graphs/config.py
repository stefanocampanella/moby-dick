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
"""Validated settings of the graphs of a model: how the mesh commands build them (the `[graph]` table of the mesh
configs), the settings of moby-dick make-icosahedral-mesh, and the graph store a training config reads."""

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat

from mobydick.config import DataPath


class GraphConfig(BaseModel):
  """The grid of the model and its graphs to and from the meshes, written to the graph store with them
  (`mobydick.graphs.model_graphs`)."""

  model_config = ConfigDict(extra="forbid")

  mask: DataPath = Field(
    description="Boolean (lat, lon) mask written by moby-dick download-mask: its unmasked points are the grid nodes. "
    "Relative to the data directory (moby-dick --data-dir) unless absolute"
  )
  radius_query_fraction_edge_length: PositiveFloat = Field(
    description="Encoder radius at each mesh vertex, as a fraction of the longest triangle edge at it "
    "(mobydick.graphs.mesh.longest_incident_edges; GraphCast used the longest edge of the whole finest mesh), for the encoder "
    "from the grid and from each mesh to the next coarser one. 0.6 already connects every grid point inside a "
    "triangle; GraphCast found that 1 gives better predictions, but it triples the encoder edges of the ocean meshes"
  )
  decoder_circumradius_factor: float = Field(
    ge=1.0,
    description="Decoder cutoff, for the decoder to the grid and from each mesh to the next finer one: a node whose "
    "projection onto the plane of its closest face is farther than this many circumradii from the face's "
    "circumcentre gets no decoder edges (e.g. a node in a basin that the mesh leaves out). At least 1, which keeps "
    "every node inside a face; inf keeps every node",
  )


class IcosahedralMeshConfig(BaseModel):
  """Settings of moby-dick make-icosahedral-mesh: the icosahedral multi-mesh refined `splits` times, written with the
  grid and the graphs of `graph` to a graph store."""

  model_config = ConfigDict(extra="forbid")

  description: str = ""
  license: str = ""
  splits: NonNegativeInt
  graph: GraphConfig


class GraphStoreConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  path: DataPath = Field(
    description="Graph store of the model (make-ocean-mesh, make-icosahedral-mesh): its grid, mask, mesh and graphs. Relative to the data "
    "directory (moby-dick --data-dir) unless absolute"
  )
