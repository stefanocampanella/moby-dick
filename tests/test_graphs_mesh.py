# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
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
#
# The merging tests come from the absltest tests of the original GraphCast code (icosahedral_mesh), ported to
# pytest and updated for this fork.
"""Tests for mobydick.graphs.mesh (the merging tests come from the legacy icosahedral_mesh tests)."""

import dataclasses

import numpy as np
import pytest

from mobydick.geometry.gis import _cartesian_wkt
from mobydick.graphs import icosahedral
from mobydick.graphs import mesh as mesh_graph


@pytest.mark.parametrize("splits", list(range(4)))
def test_merge_meshes(splits):
  """The merged multi-mesh keeps the finest level's vertices and faces, with the edges of the faces of all levels
  (upstream GraphCast kept the faces of all levels)."""
  mesh_hierarchy = icosahedral.get_hierarchy_of_triangular_meshes_for_sphere(splits=splits)
  mesh = mesh_graph.merge_meshes(mesh_hierarchy)

  # Vertices and faces of the finest mesh, edges of the faces of all levels.
  all_faces = np.concatenate([m.faces for m in mesh_hierarchy], axis=0)
  expected_senders, expected_receivers = mesh_graph.faces_to_edges(all_faces)
  assert isinstance(mesh, mesh_graph.MeshGraph)
  np.testing.assert_array_equal(mesh.vertices, mesh_hierarchy[-1].vertices)
  np.testing.assert_array_equal(mesh.faces, mesh_hierarchy[-1].faces)
  np.testing.assert_array_equal(mesh.edges[0], expected_senders)
  np.testing.assert_array_equal(mesh.edges[1], expected_receivers)
  assert mesh.spatial_reference_system == mesh_hierarchy[-1].spatial_reference_system


def test_merge_meshes_rejects_non_nested_vertices():
  """Levels must be nested: a finer level whose leading vertices are not the coarser level's is rejected."""
  coarse, fine = icosahedral.get_hierarchy_of_triangular_meshes_for_sphere(splits=1)
  shuffled = mesh_graph.TriangleMesh(vertices=fine.vertices[::-1], faces=fine.faces)
  with pytest.raises(AssertionError):
    mesh_graph.merge_meshes([coarse, shuffled])


def test_merge_meshes_rejects_mixed_spatial_reference_systems():
  """All levels must be in the same coordinates: a level in another spatial reference system is rejected."""
  coarse, fine = icosahedral.get_hierarchy_of_triangular_meshes_for_sphere(splits=1)
  relabelled = mesh_graph.TriangleMesh(
    vertices=fine.vertices, faces=fine.faces, spatial_reference_system=_cartesian_wkt
  )
  with pytest.raises(AssertionError):
    mesh_graph.merge_meshes([coarse, relabelled])


def test_faces_to_edges():
  """Each face gives its three directed edges, in the documented order: first edges of all faces, then second, …;
  the reverses of edges that belong to one face only (here all of them: two separate triangles) follow."""
  faces = np.array([[0, 1, 2], [3, 4, 5]])

  # This also documents the order of the edges returned by the method.
  face_edges = np.array([[0, 1], [3, 4], [1, 2], [4, 5], [2, 0], [5, 3]])
  expected_edges = np.concatenate([face_edges, face_edges[:, ::-1]])
  expected_senders = expected_edges[:, 0]
  expected_receivers = expected_edges[:, 1]

  senders, receivers = mesh_graph.faces_to_edges(faces)

  np.testing.assert_array_equal(senders, expected_senders)
  np.testing.assert_array_equal(receivers, expected_receivers)


def test_faces_to_edges_of_open_and_closed_meshes_go_both_ways():
  """On an open mesh (two triangles sharing an edge, like a coastline's last faces) the boundary edges get their
  reverse, so every edge goes both ways: messages can run along the boundary in both directions (they could not
  before Nov 2026). A closed mesh keeps exactly its 3 * num_faces face edges, as in GraphCast."""
  senders, receivers = mesh_graph.faces_to_edges(np.array([[0, 1, 2], [0, 2, 3]]))
  edges = set(zip(senders.tolist(), receivers.tolist(), strict=True))
  assert len(edges) == len(senders) == 10  # 5 undirected edges, the shared one 0-2 once per direction
  assert all((b, a) in edges for a, b in edges)
  octahedron = _octahedron()
  senders, receivers = mesh_graph.faces_to_edges(octahedron.faces)
  assert len(senders) == 3 * len(octahedron.faces)
  edges = set(zip(senders.tolist(), receivers.tolist(), strict=True))
  assert len(edges) == len(senders) and all((b, a) in edges for a, b in edges)


def test_longest_incident_edges():
  """Each vertex gets the length of its longest triangle edge (straight line): here a 3-4-5 right triangle; a vertex in
  no triangle gets 0 (edges outside the triangles, like a multi-mesh's coarser edges, do not count)."""
  vertices = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [10.0, 10.0, 10.0]])
  longest = mesh_graph.longest_incident_edges(vertices, np.array([[0, 1, 2]]))
  np.testing.assert_allclose(longest, [4.0, 5.0, 5.0, 0.0])


def test_faces_to_edges_keeps_each_edge_once_with_a_flipped_face():
  """Two faces running their shared edge in the same direction (a flipped face) give it once and its reverse once,
  not twice each, which would make messages across it count double; edge order is that of first appearance."""
  senders, receivers = mesh_graph.faces_to_edges(np.array([[0, 1, 2], [0, 1, 3]]))
  edges = list(zip(senders.tolist(), receivers.tolist(), strict=True))
  assert len(edges) == len(set(edges)) == 10
  assert all((b, a) in edges for a, b in edges)
  assert edges[:2] == [(0, 1), (1, 2)]


def test_directed_edge_codes_refuse_overflow_and_bad_indices():
  """Edge codes are uint64 and one-to-one up to 2**32 nodes; more nodes, or indices outside [0, num_nodes), would wrap
  around and merge different edges, so they are errors instead."""
  codes = mesh_graph.directed_edge_codes(np.array([0, 2]), np.array([1, 0]), 3)
  assert codes.dtype == np.uint64 and codes.tolist() == [1, 6]
  big = mesh_graph.MAX_NODES_FOR_EDGE_CODES
  assert mesh_graph.directed_edge_codes(np.array([big - 1]), np.array([big - 1]), big)[0] == np.uint64(2**64 - 1)
  with pytest.raises(ValueError, match="num_nodes"):
    mesh_graph.directed_edge_codes(np.array([0]), np.array([0]), big + 1)
  with pytest.raises(ValueError, match="sender"):
    mesh_graph.directed_edge_codes(np.array([-1]), np.array([0]), 3)
  with pytest.raises(ValueError, match="receiver"):
    mesh_graph.directed_edge_codes(np.array([0]), np.array([3]), 3)


def _octahedron(radius: float = 1.0) -> mesh_graph.TriangleMesh:
  """Vertices at the poles and on the equator at longitudes 0, 90, 180, 270."""
  vertices = radius * np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
  faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]])
  return mesh_graph.TriangleMesh(vertices=vertices, faces=faces)


def _shuffled(splits: int = 3) -> mesh_graph.MeshData:
  """An icosahedral mesh, with only the edges of its triangles, whose nodes are in random order and have a mesh size and
  node tags of their own: what a mesh generator may give."""
  mesh = icosahedral.get_multi_mesh_data(splits)
  num_nodes = len(mesh.mesh_graph.vertices)
  graph = dataclasses.replace(
    mesh.mesh_graph, edges=mesh_graph.faces_to_edges(mesh.mesh_graph.faces), node_tags=np.arange(num_nodes) + 1
  )
  mesh = dataclasses.replace(mesh, mesh_graph=graph, mesh_size=np.arange(num_nodes, dtype=float))
  return mesh_graph.reorder_nodes(mesh, np.random.default_rng(0).permutation(num_nodes))


def test_reordered_nodes_give_the_same_mesh():
  """Renumbering the nodes moves everything that belongs to a node with it (position, mesh size, tag), and the faces and
  edges connect the same nodes as before; the edges end up sorted by receiver, then sender. An index left behind would
  connect distant nodes without any error."""
  mesh = _shuffled()
  order = mesh_graph.nearby_node_order(mesh.mesh_graph)
  np.testing.assert_array_equal(np.sort(order), np.arange(len(mesh.mesh_graph.vertices)))
  result = mesh_graph.reorder_nodes(mesh, order)
  old, new = mesh.mesh_graph, result.mesh_graph
  assert mesh.mesh_size is not None and result.mesh_size is not None
  assert old.node_tags is not None and new.node_tags is not None
  np.testing.assert_array_equal(new.vertices, old.vertices[order])
  np.testing.assert_array_equal(result.mesh_size, mesh.mesh_size[order])
  np.testing.assert_array_equal(new.node_tags, old.node_tags[order])
  np.testing.assert_array_equal(order[new.faces], old.faces)
  senders, receivers = new.edges
  np.testing.assert_array_equal(np.lexsort((senders, receivers)), np.arange(len(senders)))
  assert len(senders) == len(old.edges[0])
  assert set(zip(order[senders], order[receivers], strict=True)) == set(zip(*old.edges, strict=True))


def test_neighbours_get_close_indices():
  """The order puts neighbours near each other in memory, whatever the order of the mesh: on a mesh of 642 nodes in random
  order, the two ends of an edge are far less apart than the hundreds of positions they start with."""
  mesh = _shuffled()
  result = mesh_graph.reorder_nodes(mesh, mesh_graph.nearby_node_order(mesh.mesh_graph))
  before, after = (np.abs(np.subtract(*data.mesh_graph.edges)) for data in (mesh, result))
  assert np.median(before) > 150 and after.max() < 70


def test_the_order_covers_separate_pieces():
  """A mesh in pieces (enclosed seas), with a node in no edge, still gets every node once: the order is made piece by
  piece."""
  graph = mesh_graph.MeshGraph(
    vertices=np.eye(7, 3),
    faces=np.array([[0, 2, 4], [1, 3, 5]]),
    edges=(np.array([0, 2, 4, 1]), np.array([2, 4, 0, 3])),
  )
  np.testing.assert_array_equal(np.sort(mesh_graph.nearby_node_order(graph)), np.arange(7))


def test_the_order_does_not_depend_on_the_machine():
  """Nodes with as many neighbours are taken in the order they have. On a ring all of them tie: the walk starts at node 0
  and goes round both ways, the smaller index first. With an unstable sort of the ties the start would depend on the
  processor, and the same mesh made on two machines would give stores with different digests, so that a model trained
  on one would be refused on the other."""
  nodes = np.arange(100)
  graph = mesh_graph.MeshGraph(
    vertices=np.zeros((100, 3)), faces=np.zeros((0, 3), int), edges=(nodes, np.roll(nodes, -1))
  )
  both_ways = np.stack([nodes[1:50], nodes[:50:-1]], axis=1).reshape(-1)
  np.testing.assert_array_equal(mesh_graph.nearby_node_order(graph)[::-1], [0, *both_ways, 50])
