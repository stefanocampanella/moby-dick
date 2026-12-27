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
"""The node sets and graphs of a model on a grid and a hierarchy of meshes, from its graph store
(`mobydick.graphs.model_graphs.ModelGraphs`, the graphs the model trains on):
- grid -> mesh 0 and mesh i-1 -> mesh i: the encoders (radius query);
- processors: the mesh's edges (`MeshGraph.edges`: every face edge in both directions, or the multi-mesh's edges);
- mesh i -> mesh i-1 and mesh 0 -> grid: the decoders (the 3 vertices of the closest face of each receiver, none for
  a receiver too far from the mesh).
"""

import dataclasses
from typing import Literal

import numpy as np

from mobydick.geometry.gis import cartesian_to_lat_lon
from mobydick.graphs.mesh import MeshGraph
from mobydick.graphs.model_graphs import ModelGraphs

GraphKind = Literal["encoder", "processor", "decoder"]


@dataclasses.dataclass(frozen=True)
class NodeSet:
  """Nodes of a grid (its unmasked points) or of a mesh (its vertices), with their positions in degrees."""

  name: str  # "grid" or "mesh_<level>"
  lat: np.ndarray
  lon: np.ndarray

  @property
  def size(self) -> int:
    return len(self.lat)


@dataclasses.dataclass(frozen=True)
class Graph:
  """Directed edges from `sender_nodes` to `receiver_nodes`: edge k goes from sender node `senders[k]` to receiver node
  `receivers[k]`. Processors have the same sender and receiver nodes, and their mesh (for the triangle quality)."""

  name: str  # e.g. "grid_to_mesh_0", "mesh_0", "mesh_0_to_grid"
  kind: GraphKind
  senders: np.ndarray
  receivers: np.ndarray
  sender_nodes: NodeSet
  receiver_nodes: NodeSet
  mesh: MeshGraph | None = None
  weights: np.ndarray | None = None  # Of the interpolation, for the decoders between meshes.


def graph_list(graphs: ModelGraphs) -> list[Graph]:
  """The graphs of a model: the encoders (finest first), the processors (finest first) and the decoders (coarsest
  first), i.e. in the order data flows through them. Grid nodes are the unmasked grid points, row-major; mesh nodes are
  the mesh vertices."""
  grid = graphs.grid
  # The grid coordinates of the nodes, as the model uses them (float32).
  nodes_lon, nodes_lat = np.meshgrid(np.asarray(grid.lon, np.float32), np.asarray(grid.lat, np.float32))
  points = graphs.grid_points
  lower = NodeSet("grid", nodes_lat.reshape(-1)[points], nodes_lon.reshape(-1)[points])
  encoders, processors, decoders = [], [], []
  for level, mesh_data in enumerate(graphs.meshes):
    mesh = mesh_data.mesh_graph
    nodes = NodeSet(f"mesh_{level}", *cartesian_to_lat_lon(np.asarray(mesh.vertices)))
    encoder, decoder = graphs.encoders[level], graphs.decoders[level]
    encoders.append(Graph(f"{lower.name}_to_{nodes.name}", "encoder", encoder.senders, encoder.receivers, lower, nodes))
    senders, receivers = (np.asarray(e) for e in mesh.edges)
    processors.append(Graph(nodes.name, "processor", senders, receivers, nodes, nodes, mesh))
    name, weights = f"{nodes.name}_to_{lower.name}", decoder.weights if level else None
    decoders.append(Graph(name, "decoder", decoder.senders, decoder.receivers, nodes, lower, weights=weights))
    lower = nodes
  return encoders + processors + decoders[::-1]
