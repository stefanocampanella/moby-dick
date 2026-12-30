# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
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
#
# Contains code from GraphCast's icosahedral_mesh.py (merge_meshes, faces_to_edges), modified by Stefano
# Campanella; the changes are in the git history.
# TODO: MeshGraph and TriangleMesh share most of the code, refactor
# TODO: TriangleMesh could easily hold possibly square meshes, not just triangular ones.
"""Utils for working with (multi-)mesh graphs and geospatial graphs."""

import dataclasses
import itertools
from collections.abc import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from mobydick.geometry.gis import (
  _cartesian_wkt,
  cartesian_to_lat_lon,
  lat_lon_to_cartesian,
)


@dataclasses.dataclass(frozen=True)
class TriangleMesh:
  """Data structure for triangular meshes on a geoid.

  Attributes:
    vertices: spatial positions of the vertices of the mesh of shape
        [num_vertices, num_dims].
    faces: triangular faces of the mesh of shape [num_faces, 3]. Contains
        integer indices into `vertices`.
    spatial_reference_system: reference system of coordinates of the vertices.
    node_tags: (optional) integer array of shape [num_vertices] with tags for interoperability with seamsh.
  """

  vertices: np.ndarray
  faces: np.ndarray
  spatial_reference_system: str = _cartesian_wkt
  node_tags: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class MeshGraph:
  """Data structure for (multi-)mesh-graphs on a geoid.

  Attributes:
    vertices: same as TriangleMesh.vertices.
    faces: same as TriangleMesh.faces.
    edges: cumulated edges of all the triangular meshes used in building the multi-mesh graph.
    spatial_reference_system: reference system of coordinates of the vertices.
    node_tags: (optional) integer array of shape [num_vertices] with tags for interoperability with seamsh.
  """

  vertices: np.ndarray
  faces: np.ndarray
  edges: tuple[np.ndarray, np.ndarray]
  spatial_reference_system: str = _cartesian_wkt
  node_tags: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class MeshData:
  """Data structure containing mesh graph and additional information."""

  mesh_graph: MeshGraph
  mesh_size: np.ndarray | None
  description: list[str]
  license: list[str]


Mesh = TriangleMesh | MeshGraph


def merge_meshes(mesh_list: Sequence[TriangleMesh]) -> MeshGraph:
  """Merges all meshes into one. Assumes the last mesh is the finest.

  Args:
     mesh_list: Sequence of meshes, from coarse to fine refinement levels. The
       vertices and faces may contain those from preceding, coarser levels.

  Returns:
     `MultiMeshGraph` for which the vertices and faces correspond to the highest
     resolution mesh in the hierarchy, and the edges are computed from the join set of the
     faces at all levels of the hierarchy. All levels must share their spatial reference system,
     which the result keeps.
  """
  for mesh_i, mesh_ip1 in itertools.pairwise(mesh_list):
    num_nodes_mesh_i = mesh_i.vertices.shape[0]
    assert np.allclose(mesh_i.vertices, mesh_ip1.vertices[:num_nodes_mesh_i])
    assert mesh_i.spatial_reference_system == mesh_ip1.spatial_reference_system

  all_faces = np.concatenate([mesh.faces for mesh in mesh_list], axis=0)
  all_edges = faces_to_edges(all_faces)
  finest_mesh_vertices = mesh_list[-1].vertices
  finest_mesh_faces = mesh_list[-1].faces

  return MeshGraph(
    vertices=finest_mesh_vertices,
    edges=all_edges,
    faces=finest_mesh_faces,
    spatial_reference_system=mesh_list[-1].spatial_reference_system,
  )


def faces_to_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Transforms triangular faces to sender and receiver indices, every edge in both directions.

  Each face [a, b, c] gives the edges a->b, b->c and c->a (first edges of all faces, then second, then third).
  With consistently oriented faces, an interior edge is shared by two faces that traverse it in opposite directions,
  so both directions are already there. A boundary edge belongs to one face only (e.g. along the coastline of an
  ocean mesh), so its reverse is appended after the face edges. On a closed mesh (GraphCast's sphere) there are no
  boundary edges and the result is the 3 * num_faces face edges, as in GraphCast. Before Nov 2026 the reverses were
  missing, so messages ran along the boundary of open meshes in one direction only.

  Args:
     faces: Integer array of shape [num_faces, 3]. Contains node indices
        adjacent to each face.
  Returns:
     Tuple with sender/receiver indices, each of shape [num_edges], num_edges = 3 * num_faces + boundary edges.
  """
  assert faces.ndim == 2
  assert faces.shape[-1] == 3
  senders = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
  receivers = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
  num_nodes = int(faces.max(initial=-1)) + 1
  # The face edges whose reverse is not among the face edges are the boundary edges: append the reverses
  # (receiver -> sender) after the face edges, which keep their positions.
  boundary = reverse_is_missing(senders, receivers, num_nodes)
  senders, receivers = np.concatenate([senders, receivers[boundary]]), np.concatenate([receivers, senders[boundary]])
  # Each directed edge once, in order of first appearance. A consistently oriented mesh has no duplicates (nothing
  # changes); two faces running a shared edge in the same direction (a flipped face) would otherwise give it twice,
  # and its reverse twice, so that messages across it would count double.
  _, first = np.unique(directed_edge_codes(senders, receivers, num_nodes), return_index=True)
  keep = np.sort(first)
  return senders[keep], receivers[keep]


def nearby_node_order(graph: MeshGraph) -> np.ndarray:
  """An order of the nodes of `graph` (the old index of each new node) that gives neighbours close indices, whatever
  the order the mesh was made in: reverse Cuthill-McKee on the edges, taken in both directions.

  Each connected piece is walked breadth first from a node with the fewest neighbours, the neighbours of a node by
  their own number of neighbours, and the whole order is reversed. Nodes with as many neighbours, most of a mesh, are
  taken in the order they have, so that a mesh gets the same numbers on every machine: with
  `scipy.sparse.csgraph.reverse_cuthill_mckee` they depend on the processor, which decides how NumPy sorts equal values.
  """
  num_nodes = len(graph.vertices)
  senders, receivers = graph.edges
  adjacency = sparse.coo_matrix((np.ones(len(senders)), (senders, receivers)), shape=(num_nodes, num_nodes)).tocsr()
  adjacency = (adjacency + adjacency.T).tocsr()
  # With the nodes numbered by degree, a breadth-first walk, which takes neighbours by index, takes them by degree.
  by_degree = np.argsort(np.diff(adjacency.indptr), kind="stable")
  adjacency = adjacency[by_degree][:, by_degree].tocsr()
  adjacency.sort_indices()
  _, pieces = csgraph.connected_components(adjacency, directed=False)
  _, starts = np.unique(pieces, return_index=True)
  walks = [
    csgraph.breadth_first_order(adjacency, start, return_predecessors=False) for start in np.sort(starts).tolist()
  ]
  return by_degree[np.concatenate(walks)[::-1]]


def reorder_nodes(mesh: MeshData, order: np.ndarray) -> MeshData:
  """The same mesh with its nodes in `order` (the old index of each new node) and its edges sorted by receiver, then
  sender. The faces keep their order and orientation."""
  graph = mesh.mesh_graph
  new_index = np.empty(len(order), dtype=np.int64)
  new_index[order] = np.arange(len(order))
  senders, receivers = (new_index[np.asarray(ends)] for ends in graph.edges)
  by_receiver = np.lexsort((senders, receivers))
  return dataclasses.replace(
    mesh,
    mesh_graph=dataclasses.replace(
      graph,
      vertices=graph.vertices[order],
      faces=new_index[np.asarray(graph.faces)],
      edges=(senders[by_receiver], receivers[by_receiver]),
      node_tags=None if graph.node_tags is None else graph.node_tags[order],
    ),
    mesh_size=None if mesh.mesh_size is None else mesh.mesh_size[order],
  )


# Largest number of nodes whose edge codes fit in uint64: num_nodes**2 <= 2**64.
MAX_NODES_FOR_EDGE_CODES = 2**32


def directed_edge_codes(senders: np.ndarray, receivers: np.ndarray, num_nodes: int) -> np.ndarray:
  """One integer per directed edge (s, r): s * num_nodes + r, as uint64.

  With 0 <= s, r < num_nodes the encoding is one-to-one (s and r are its quotient and remainder by num_nodes), so
  comparing integers compares edges, and numpy set operations (`np.isin`, `np.unique`: sorting, O(E log E)) handle all
  edges at once instead of a Python loop over pairs. The largest code is num_nodes**2 - 1: uint64 holds it up to
  2**32 (~4.3 billion) nodes (the 25 km mesh has 704,078); beyond, or with indices outside [0, num_nodes), the codes
  would wrap around and merge different edges, so that is an error.
  """
  senders, receivers = np.asarray(senders), np.asarray(receivers)
  if not 0 <= num_nodes <= MAX_NODES_FOR_EDGE_CODES:
    raise ValueError(f"{num_nodes} nodes: edge codes need 0 <= num_nodes <= {MAX_NODES_FOR_EDGE_CODES}")
  for name, indices in (("sender", senders), ("receiver", receivers)):
    if indices.size and (indices.min() < 0 or indices.max() >= num_nodes):
      raise ValueError(f"{name} indices must be in [0, {num_nodes}), got [{indices.min()}, {indices.max()}]")
  return senders.astype(np.uint64) * np.uint64(num_nodes) + receivers.astype(np.uint64)


def reverse_is_missing(senders: np.ndarray, receivers: np.ndarray, num_nodes: int) -> np.ndarray:
  """For each directed edge, whether its reverse (receiver -> sender) is not among the edges."""
  forward = directed_edge_codes(senders, receivers, num_nodes)
  backward = directed_edge_codes(receivers, senders, num_nodes)
  return ~np.isin(backward, forward)


def longest_incident_edges(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
  """Length of the longest triangle edge at each vertex (straight line, in the units of `vertices`; 0 for a vertex in
  no face).

  The encoder's radius at each mesh vertex is a fraction of it (`radius_query_fraction_edge_length`). Only the
  triangles count, not a multi-mesh's coarser edges. A point inside a triangle is never farther from a vertex than
  that vertex's longest edge in the triangle (the farthest point of a triangle from a vertex is another vertex), and
  with the fraction 0.6 every point inside a triangle of the ocean meshes and of the icosahedral mesh reaches at
  least one vertex (checked on the 120, 50 and 25 km meshes and icosahedral M6, Nov 2026). The mesh size field the
  radius used before is the target size, smaller than the actual edges along coastlines, where it left points
  inside triangles without encoder edges (1,129 at 120 km).

  Args:
    vertices: Coordinates [num_vertices, 3].
    faces: Vertex indices [num_faces, 3].
  """
  # The three edges of every face, (v0, v1), (v1, v2), (v2, v0): an edge shared by two faces counts twice, which a
  # maximum ignores, so the deduplicated edges of faces_to_edges are not needed.
  faces = np.asarray(faces)
  senders, receivers = faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)
  # CHORD DISTANCE (straight line through the Earth), as the encoder's radius query (connectivity.
  # get_points_to_mesh_edges, a k-d tree in Earth-centred coordinates) and the triangles themselves: the two must use
  # the same metric. Using geodesic distances instead (planned) means changing both; at the mesh sizes in use the chord
  # is shorter than the geodesic by about d³ / (24 R²): 0.0003 % at 120 km.
  lengths = np.linalg.norm(vertices[senders] - vertices[receivers], axis=-1)
  longest = np.zeros(len(vertices), dtype=lengths.dtype)
  # Every edge counts for both its vertices.
  np.maximum.at(longest, senders, lengths)
  np.maximum.at(longest, receivers, lengths)
  return longest


def boundary_vertices(faces: np.ndarray, num_vertices: int) -> np.ndarray:
  """Whether each vertex is on the boundary of the triangulation: an endpoint of an edge that belongs to one face only
  (the coastline of an ocean mesh; none on a closed mesh)."""
  faces = np.asarray(faces)
  edges = np.sort(np.stack([faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)], axis=1), axis=1)
  unique, counts = np.unique(edges, axis=0, return_counts=True)
  boundary = np.zeros(num_vertices, dtype=bool)
  boundary[unique[counts == 1].reshape(-1)] = True
  return boundary


def face_rows_from_boundary(faces: np.ndarray, num_vertices: int) -> np.ndarray:
  """Distance of each face from the boundary in rows of faces: 0 for a face with a vertex on the boundary
  (`boundary_vertices`), 1 for a face sharing a vertex with a row-0 face, 2 for any deeper face."""
  faces = np.asarray(faces)
  on_boundary = boundary_vertices(faces, num_vertices)
  rows = np.full(len(faces), 2, dtype=np.int8)
  row0 = on_boundary[faces].any(axis=1)
  rows[row0] = 0
  near = np.zeros(num_vertices, dtype=bool)
  near[faces[row0].reshape(-1)] = True
  rows[~row0 & near[faces].any(axis=1)] = 1
  return rows


def face_components(faces: np.ndarray, num_vertices: int) -> tuple[int, np.ndarray]:
  """Connected components of a triangulation (faces sharing a vertex belong to the same one): their number and the
  component of each vertex. Vertices in no face are components of their own."""
  faces = np.asarray(faces)
  senders, receivers = faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)
  adjacency = sparse.coo_matrix(
    (np.ones(len(senders), dtype=np.int8), (senders, receivers)), shape=(num_vertices, num_vertices)
  )
  count, labels = csgraph.connected_components(adjacency, directed=False)
  return int(count), labels


def small_components(vertices: np.ndarray, faces: np.ndarray, max_faces: int) -> list[dict[str, float | int]]:
  """The connected components of a triangulation with at most `max_faces` faces, e.g. an enclosed sea meshed as one
  triangle at a coarse resolution: faces, vertices, and the latitude and longitude (degrees) of their mean vertex
  position, largest first.

  Args:
    vertices: Earth-centred coordinates [num_vertices, 3] (metres).
    faces: Vertex indices [num_faces, 3].
    max_faces: Largest number of faces of a component reported.
  """
  faces, vertices = np.asarray(faces), np.asarray(vertices, np.float64)
  _, labels = face_components(faces, len(vertices))
  faces_per_component = np.bincount(labels[faces[:, 0]], minlength=labels.max(initial=0) + 1)
  vertices_per_component = np.bincount(labels, minlength=len(faces_per_component))
  small = np.flatnonzero((faces_per_component > 0) & (faces_per_component <= max_faces))
  result = []
  for component in sorted(small, key=lambda c: (-faces_per_component[c], c)):
    # The mean direction of the vertices on the unit sphere, normalised (the mean of points is inside the Earth).
    lat, lon = cartesian_to_lat_lon(vertices[labels == component])
    centre = lat_lon_to_cartesian(lat, lon, unit_sphere=True).mean(axis=0)
    lat, lon = cartesian_to_lat_lon(centre / np.linalg.norm(centre), unit_sphere=True)
    result.append(
      {
        "faces": int(faces_per_component[component]),
        "vertices": int(vertices_per_component[component]),
        "lat": float(lat),
        "lon": float(lon),
      }
    )
  return result


def format_position(lat: float, lon: float) -> str:
  """A position for messages: absolute degrees with the hemispheres, e.g. "20.00° S, 30.00° W"."""
  return f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
