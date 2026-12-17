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
"""The graphs of a model on a grid and one mesh or a hierarchy of meshes (finest first), built once and written to a
graph file (`mobydick.graph_file`) by the mesh commands.

The node sets are the grid nodes (the unmasked grid points, row-major over the flattened grid) and the vertices of each
mesh. Between each level and the next (the grid and mesh 0, mesh l-1 and mesh l):
- the encoder, lower -> upper: every node of the lower level within the radius of a vertex of the upper mesh, a
  fraction of the longest triangle edge at that vertex (`mesh_graph.longest_incident_edges`);
- the decoder, upper -> lower: the 3 vertices of the upper mesh's face closest to each node of the lower level (the face
  containing it, or the nearest one for a node outside the mesh), with the barycentric weights of the closest point. A
  node whose projection onto the plane of that face is farther from the face's circumcentre than
  `decoder_circumradius_factor` circumradii gets no decoder edges: a node far outside the mesh, e.g. in a basin that a
  coarser mesh leaves out, is not decoded from a distant face (in a hierarchy the finer mesh keeps its own state there;
  a grid node gets only the update of its own state).
The processor of each mesh is its edges (`MeshGraph.edges`).
"""

import dataclasses
import logging
from collections.abc import Sequence

import numpy as np

from mobydick.basis_utils import barycentric_coordinates, circumcircle_distances
from mobydick.dataloader_utils import Grid
from mobydick.mesh_connectivity import get_points_to_mesh_edges, grid_lat_lon_to_coordinates
from mobydick.mesh_graph import Mesh, MeshData, longest_incident_edges

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, eq=False)
class Bipartite:
  """Directed edges from the nodes of one level to those of the next: edge k goes from sender `senders[k]` to receiver
  `receivers[k]`. Decoders also hold the barycentric weight of each edge (0 or 3 edges per receiver, summing to 1)."""

  senders: np.ndarray
  receivers: np.ndarray
  weights: np.ndarray | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class ModelGraphs:
  """The grid, the meshes (finest first, each with its processor's edges), and between consecutive levels the encoders
  (`encoders[l]`: level l-1 -> mesh l, the grid for l = 0) and the decoders (`decoders[l]`: mesh l -> level l-1)."""

  grid: Grid
  meshes: list[MeshData]
  encoders: list[Bipartite]
  decoders: list[Bipartite]
  radius_query_fraction_edge_length: float
  decoder_circumradius_factor: float

  def __post_init__(self):
    """Checks that the graphs fit their nodes (a model gathers and scatters with their indices, which out of range
    would be clamped or dropped without an error) and that each decoder gives every node of the level below 0 or 3
    edges (the vertices of a face), and some node 3."""
    lat, lon, mask = (np.asarray(array) for array in self.grid)
    if mask.shape != (lat.size, lon.size):
      raise ValueError(f"The grid mask has shape {mask.shape}, not (lat, lon) = ({lat.size}, {lon.size})")
    if not (len(self.meshes) == len(self.encoders) == len(self.decoders)):
      raise ValueError(
        f"{len(self.meshes)} meshes need as many encoders and decoders, not {len(self.encoders)} and "
        f"{len(self.decoders)}"
      )
    sizes = [int(mask.sum())] + [len(mesh.mesh_graph.vertices) for mesh in self.meshes]
    names = ["grid"] + [f"mesh{level}" for level in range(len(self.meshes))]
    for level, mesh in enumerate(self.meshes):
      lower, upper = level, level + 1  # Indices into `sizes` and `names`.
      processor = Bipartite(*mesh.mesh_graph.edges)
      for graph, (senders, receivers), name in (
        (self.encoders[level], (lower, upper), f"{names[lower]} -> {names[upper]}"),
        (processor, (upper, upper), f"{names[upper]} processor"),
        (self.decoders[level], (upper, lower), f"{names[upper]} -> {names[lower]}"),
      ):
        if len(graph.senders) != len(graph.receivers):
          raise ValueError(f"The {name} graph has {len(graph.senders)} senders for {len(graph.receivers)} receivers")
        for indices, nodes, end in ((graph.senders, senders, "senders"), (graph.receivers, receivers, "receivers")):
          if len(indices) and (indices.min() < 0 or indices.max() >= sizes[nodes]):
            raise ValueError(f"The {name} graph has {end} outside the {sizes[nodes]} nodes of {names[nodes]}")
      edges_per_node = np.bincount(self.decoders[level].receivers, minlength=sizes[lower])
      if not np.isin(edges_per_node, (0, 3)).all() or not edges_per_node.any():
        raise ValueError(
          f"The {names[upper]} -> {names[lower]} decoder must give each node 0 or 3 edges, and some node 3"
        )

  @property
  def num_levels(self) -> int:
    return len(self.meshes)

  @property
  def grid_points(self) -> np.ndarray:
    """The index of each grid node in the flattened (row-major) grid: the unmasked points."""
    return np.flatnonzero(np.asarray(self.grid.mask, dtype=bool).reshape(-1))


def grid_node_positions(grid: Grid) -> np.ndarray:
  """Earth-centred coordinates (metres) of the grid nodes [num_grid_nodes, 3], from the float32 grid coordinates the
  model uses (in float64, points within rounding of a radius or a face edge could be connected differently)."""
  lat, lon = np.asarray(grid.lat, dtype=np.float32), np.asarray(grid.lon, dtype=np.float32)
  positions = grid_lat_lon_to_coordinates(lat, lon).reshape(-1, 3)
  return positions[np.asarray(grid.mask, dtype=bool).reshape(-1)]


def encoder(points: np.ndarray, mesh: Mesh, radius_query_fraction_edge_length: float) -> Bipartite:
  """Edges from the points [num_points, 3] to the vertices of `mesh` within their radius: the fraction of the longest
  triangle edge at each vertex."""
  radius = radius_query_fraction_edge_length * longest_incident_edges(mesh.vertices, mesh.faces)
  senders, receivers = get_points_to_mesh_edges(senders_position=points, receivers_mesh=mesh, radius=radius)
  return Bipartite(senders=senders, receivers=receivers)


def decoder(mesh: Mesh, points: np.ndarray, circumradius_factor: float) -> Bipartite:
  """Edges from the 3 vertices of the face of `mesh` closest to each point [num_points, 3] to that point, receiver by
  receiver, with the barycentric weights of the closest point in the face; none to a point whose projection onto the
  face's plane is more than `circumradius_factor` circumradii from the face's circumcentre."""
  face, weights, _ = barycentric_coordinates(mesh, points)
  faces = np.asarray(mesh.faces)[face]
  distances = circumcircle_distances(np.asarray(mesh.vertices, np.float64)[faces], points)
  # TODO: ties at the mesh's boundary. A point outside the mesh whose closest point is a boundary vertex is equally
  # close to every face sharing that vertex; the query returns one of them, and the cutoff is measured against that
  # face's circumcircle only, so whether such a point is kept can depend on the face picked (deterministically, for a
  # given mesh). Take the smallest distance over the faces sharing the vertex (a vertex-to-face lookup).
  # Written as "not beyond", so that a degenerate face (NaN) keeps its point, with the weights it got.
  kept = np.flatnonzero(~(distances > circumradius_factor))
  return Bipartite(senders=faces[kept].reshape(-1), receivers=np.repeat(kept, 3), weights=weights[kept].reshape(-1))


def build(
  meshes: Sequence[MeshData],
  grid: Grid,
  radius_query_fraction_edge_length: float,
  decoder_circumradius_factor: float,
) -> ModelGraphs:
  """The graphs of a model on `grid` and `meshes` (finest first)."""
  if not meshes:
    raise ValueError("A model needs at least one mesh")
  encoders, decoders = [], []
  lower = grid_node_positions(grid)
  for level, mesh_data in enumerate(meshes):
    mesh = mesh_data.mesh_graph
    encoders.append(encoder(lower, mesh, radius_query_fraction_edge_length))
    decoders.append(decoder(mesh, lower, decoder_circumradius_factor))
    undecoded = len(lower) - len(decoders[-1].receivers) // 3
    logger.info(
      f"mesh{level}: {len(mesh.vertices):,} vertices, {len(mesh.edges[0]):,} processor edges, "
      f"{len(encoders[-1].senders):,} encoder and {len(decoders[-1].senders):,} decoder edges to {len(lower):,} "
      f"{'grid' if level == 0 else f'mesh{level - 1}'} nodes ({undecoded:,} too far from the mesh to be decoded)"
    )
    lower = np.asarray(mesh.vertices)
  return ModelGraphs(
    grid=grid,
    meshes=list(meshes),
    encoders=encoders,
    decoders=decoders,
    radius_query_fraction_edge_length=radius_query_fraction_edge_length,
    decoder_circumradius_factor=decoder_circumradius_factor,
  )
