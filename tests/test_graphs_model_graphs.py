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
"""Tests of the graphs of a model (`mobydick.graphs.model_graphs`): the encoders (radius query) and the decoders (closest face,
with the barycentric weights: the linear basis functions of the mesh at the receivers)."""

import dataclasses

import numpy as np
import pytest
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull, Delaunay

from mobydick.geometry import basis as basis_utils
from mobydick.geometry.gis import (
  cartesian_crs,
  cartesian_to_lat_lon,
  cartesian_unit_sphere_crs,
  equirectangular_crs,
  get_transform,
)
from mobydick.geometry.grid import Grid
from mobydick.graphs import connectivity, model_graphs
from mobydick.graphs import icosahedral as icosahedral_mesh
from mobydick.graphs.mesh import Mesh, TriangleMesh, longest_incident_edges

LAT = np.arange(-85.0, 90.0, 10.0)
LON = np.arange(0.0, 360.0, 10.0)
# Mean Earth radius in metres: a sphere of the size of the meshes, which are in metres.
EARTH_RADIUS = 6.371e6


def _basis(mesh: Mesh, points: np.ndarray) -> sparse.csr_matrix:
  """The decoder from `mesh` to the points as a [num_points, num_vertices] matrix of its weights: the values of the
  mesh's linear basis functions at the points."""
  decoder = model_graphs.decoder(mesh, np.asarray(points, np.float64), 1.5)
  assert decoder.weights is not None
  return sparse.csr_matrix(
    (decoder.weights, (decoder.receivers, decoder.senders)), shape=(len(points), len(mesh.vertices))
  )


@pytest.fixture(scope="module")
def mesh():
  return icosahedral_mesh.get_multi_mesh_graph(2)


@pytest.fixture(scope="module")
def mask() -> np.ndarray:
  # Land north of 60°N and on a band of longitudes.
  mask = np.ones((LAT.size, LON.size), dtype=bool)
  mask[LAT > 60.0, :] = False
  mask[:, (LON >= 100.0) & (LON < 140.0)] = False
  return mask


def test_decoder_weights_are_the_linear_interpolation_in_the_closest_face(mesh, mask):
  """Each ocean grid point gets the barycentric weights of its closest point in the mesh face that contains it: 3
  non-negative weights per receiver summing to 1, on the vertices of the face the model's own decoder edges come from
  (`connectivity.get_mesh_to_grid_edges`), which give the closest point back. (The draft of the basis interpolated
  a dense identity matrix, 2 TB for the 25 km mesh, on a new triangulation of a stereographic projection.)"""
  # In float64, to check the geometry (float32 weights place the closest point within centimetres on these faces).
  points = model_graphs.grid_node_positions(Grid(lat=LAT, lon=LON, mask=mask))
  basis = _basis(mesh, points)

  num_valid = int(mask.sum())
  assert basis.shape == (num_valid, len(mesh.vertices))
  assert isinstance(basis, sparse.csr_matrix)
  np.testing.assert_array_equal(np.diff(basis.indptr), 3)
  assert basis.data.min() >= 0.0
  np.testing.assert_allclose(basis @ np.ones(basis.shape[1]), 1.0, rtol=1e-6)
  # The same faces as the decoder edges the model builds itself.
  senders, receivers = connectivity.get_mesh_to_grid_edges(grid_latitude=LAT, grid_longitude=LON, mesh=mesh, mask=mask)
  np.testing.assert_array_equal(np.repeat(np.arange(num_valid), 3), np.searchsorted(np.flatnonzero(mask), receivers))
  # Where the closest point is a vertex or on an edge, any face containing it is as close, and the decoder may take
  # another one (`model_graphs.break_ties`): it then holds the weighted vertices.
  for row, face in enumerate(senders.reshape(-1, 3)):
    row_vertices, row_weights = (
      array[basis.indptr[row] : basis.indptr[row + 1]] for array in (basis.indices, basis.data)
    )
    if set(row_vertices) != set(face):
      assert set(row_vertices[row_weights > model_graphs.TIE_WEIGHT_TOLERANCE]) <= set(face)
  # The weighted vertices are the closest point of the face: the offset to the grid point is normal to the face where
  # the closest point is inside it (all weights positive).
  closest = basis @ mesh.vertices
  faces = senders.reshape(-1, 3)
  a, b, c = (mesh.vertices[faces[:, i]] for i in range(3))
  normals = np.cross(b - a, c - a)
  normals /= np.linalg.norm(normals, axis=1, keepdims=True)
  offsets = points - closest
  inside = np.asarray((basis.toarray() > 1e-6).sum(axis=1)).ravel() == 3
  assert inside.mean() > 0.8
  tangential = offsets[inside] - (offsets[inside] * normals[inside]).sum(axis=1, keepdims=True) * normals[inside]
  np.testing.assert_allclose(tangential, 0.0, atol=1e-3)


def test_basis_at_the_mesh_vertices_is_the_identity(mesh):
  """At the mesh's own vertices each basis function is 1 at its vertex and 0 elsewhere."""
  basis = _basis(mesh, mesh.vertices)
  np.testing.assert_allclose(basis.toarray(), np.eye(len(mesh.vertices)), atol=1e-9)


def test_basis_at_the_vertices_of_a_finer_mesh():
  """Mesh to mesh: at the vertices of the next refinement of an icosahedral mesh (on the unit sphere, where the new
  vertices lie radially above the midpoints of the coarse edges), the coarse basis is 1 at the shared vertices and (1/2,
  1/2) on the two ends of the split edge, e.g. for hierarchical meshes."""
  _, fine = icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(1)
  coarse = icosahedral_mesh.get_multi_mesh_graph(0, crs=cartesian_unit_sphere_crs)
  basis = _basis(coarse, fine.vertices).toarray()

  num_coarse = len(coarse.vertices)
  np.testing.assert_allclose(basis[:num_coarse], np.eye(num_coarse), atol=1e-6)
  new = basis[num_coarse:]
  assert np.all((new > 1e-6).sum(axis=1) == 2)
  np.testing.assert_allclose(np.sort(new, axis=1)[:, -2:], 0.5, atol=1e-6)
  # The two ends are a coarse edge whose midpoint, pushed to the sphere, is the new vertex.
  ends = np.argsort(new, axis=1)[:, -2:]
  midpoints = coarse.vertices[ends].mean(axis=1)
  np.testing.assert_allclose(
    midpoints / np.linalg.norm(midpoints, axis=1, keepdims=True), fine.vertices[num_coarse:], atol=1e-6
  )


def _stereographic(xyz: np.ndarray) -> np.ndarray:
  """Projection from the south pole onto the equatorial plane: the north pole maps to the origin."""
  radius = np.linalg.norm(xyz, axis=1, keepdims=True)
  return 2.0 * xyz[:, :2] / (radius + xyz[:, 2:3])


def _cap(num_points: int, radius_deg: float, rng: np.random.Generator | None = None) -> np.ndarray:
  """Points on the Earth (in metres) within radius_deg of the north pole: a Fibonacci spiral, quasi-uniform, or uniform
  random points if rng is given."""
  cos_max = np.cos(np.deg2rad(radius_deg))
  if rng is None:
    i = np.arange(num_points) + 0.5
    z, phi = 1.0 - (1.0 - cos_max) * i / num_points, np.pi * (1.0 + 5**0.5) * i
  else:
    z, phi = rng.uniform(cos_max, 1.0, num_points), rng.uniform(0.0, 2.0 * np.pi, num_points)
  r = np.sqrt(1.0 - z**2)
  return EARTH_RADIUS * np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def test_basis_equals_scipy_linear_interpolation_on_a_flat_mesh():
  """On a flat triangulation, the basis equals scipy's `LinearNDInterpolator` on the same triangles applied to the
  identity matrix (the values of every basis function), which the draft computed. Points slightly off the plane get the
  values at their orthogonal projection."""
  rng = np.random.default_rng(0)
  xy = rng.uniform(0.0, 1e6, size=(60, 2))
  triangulation = Delaunay(xy)
  mesh = TriangleMesh(vertices=np.column_stack([xy, np.zeros(len(xy))]), faces=triangulation.simplices)
  query = rng.uniform(1e5, 9e5, size=(500, 2))
  query = query[triangulation.find_simplex(query) >= 0]
  offsets = rng.uniform(-1e3, 1e3, size=len(query))

  basis = _basis(mesh, np.column_stack([query, offsets])).toarray()

  expected = LinearNDInterpolator(triangulation, np.eye(len(xy)))(query)
  np.testing.assert_allclose(basis, expected, atol=1e-9)


def test_basis_equals_scipy_linear_interpolation_in_cartesian_coordinates():
  """On a closed mesh on the Earth, the basis equals scipy's `LinearNDInterpolator` in 3D Cartesian coordinates.

  scipy interpolates in the tetrahedra of a 3D Delaunay triangulation of the vertices. The mesh is convex, so its faces
  are the boundary facets of that triangulation (checked first), and on a facet the tetrahedral interpolation is the
  barycentric interpolation in the face, as in the basis. Points on the sphere between the vertices lie outside the
  polyhedron (scipy gives NaN there), so the query points are random points on the faces, which the basis gets moved
  along the face normal by up to 1 km. scipy gets them moved inwards by 1e-9 of the Earth's radius (6 mm): exactly on
  the boundary, rounding puts some outside. The interior vertex of their tetrahedron then weighs up to about 1e-6."""
  mesh = icosahedral_mesh.get_multi_mesh_graph(3)
  vertices = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces)
  hull_faces = {tuple(sorted(face)) for face in ConvexHull(vertices).simplices}
  assert hull_faces == {tuple(sorted(face)) for face in faces}

  rng = np.random.default_rng(0)
  face_ids = rng.integers(0, len(faces), 2000)
  corners = vertices[faces[face_ids]]
  on_faces = (rng.dirichlet(np.ones(3), size=len(face_ids))[:, :, None] * corners).sum(axis=1)
  normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  normals /= np.linalg.norm(normals, axis=1, keepdims=True)
  offsets = rng.uniform(-1e3, 1e3, size=(len(face_ids), 1))

  basis = _basis(mesh, on_faces + offsets * normals).toarray()

  expected = LinearNDInterpolator(Delaunay(vertices), np.eye(len(vertices)))(on_faces * (1.0 - 1e-9))
  np.testing.assert_allclose(basis, expected, atol=1e-5)


@pytest.mark.parametrize("cap_radius", [20.0, 5.0, 2.5])
def test_basis_against_the_stereographic_draft(cap_radius):
  """The draft interpolated in a stereographic projection (scipy's `LinearNDInterpolator`), the basis on the flat faces
  of the mesh: on the same triangles, they differ by the curvature of the projection, O(edge²) (edges in radians).
  The caps have edges of 1.9°, 0.47° and 0.24° (the 25 km mesh: 0.22°). The difference is far below the interpolation
  error itself.

  In metres, as the meshes are written: trimesh's closest point compares squared distances with an absolute tolerance
  (1e-8), so on the unit sphere it picks wrong points for edges below about 1°."""
  vertices = _cap(400, cap_radius)
  faces = Delaunay(_stereographic(vertices)).simplices
  mesh = TriangleMesh(vertices=vertices, faces=faces)
  points = _cap(2000, 0.6 * cap_radius, rng=np.random.default_rng(0))

  basis = _basis(mesh, points).toarray()

  draft = LinearNDInterpolator(_stereographic(vertices), np.eye(len(vertices)))(_stereographic(points))
  edge = np.median(np.linalg.norm(vertices[faces[:, 0]] - vertices[faces[:, 1]], axis=1)) / EARTH_RADIUS
  # Also near an edge, where the two may pick the two faces on either side, with O(edge²) weights on their third
  # vertices.
  assert np.abs(basis - draft).max() < 1.5 * edge**2

  def smooth(xyz):
    x, y, z = (xyz / EARTH_RADIUS).T
    return np.sin(3.0 * x) * np.cos(2.0 * y) + z

  difference = np.abs(basis @ smooth(vertices) - draft @ smooth(vertices)).max()
  assert difference < 0.5 * np.abs(basis @ smooth(vertices) - smooth(points)).max()


def _smooth_function(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
  """A smooth function on the Earth, of geodetic latitude and longitude in degrees."""
  lat, lon = np.deg2rad(lat), np.deg2rad(lon)
  return np.sin(lat) ** 2 + np.cos(lat) * np.sin(2 * lon) + 0.5 * np.cos(lat) ** 2 * np.cos(3 * lon)


def test_grid_basis_interpolates_a_function_given_at_the_mesh_vertices(mask):
  """The basis times the values of a smooth function at the mesh vertices gives its values at the ocean grid points
  within the error of linear interpolation, which shrinks as the square of the edge length (4 times per refinement)."""
  lat_grid, lon_grid = np.meshgrid(LAT, LON, indexing="ij")
  expected = _smooth_function(lat_grid, lon_grid)[mask]
  to_lat_lon = get_transform(cartesian_crs, equirectangular_crs)
  errors = []
  for splits in (3, 4, 5):
    mesh = icosahedral_mesh.get_multi_mesh_graph(splits)
    lon_mesh, lat_mesh = np.asarray(to_lat_lon(mesh.vertices)).T
    basis = _basis(mesh, model_graphs.grid_node_positions(Grid(lat=LAT, lon=LON, mask=mask)))
    errors.append(np.abs(basis @ _smooth_function(lat_mesh, lon_mesh) - expected).max())
  # Finest edges about 950, 480 and 240 km: maximum errors 0.071, 0.023, 0.0058 (the function's second derivatives
  # reach about 4.5).
  assert errors[-1] < 1e-2
  ratios = np.array(errors[:-1]) / np.array(errors[1:])
  assert np.all((ratios > 3.0) & (ratios < 5.5)), (errors, ratios)


def test_points_closest_to_a_degenerate_face_get_its_nearest_vertex():
  """A face of zero area has no barycentric coordinates: a point closest to it gets weight 1 on the face's vertex
  nearest to it, instead of NaN weights (which an interpolating decoder would spread)."""
  vertices = np.array([[0.0, 0.0, 0.0], [1e5, 0.0, 0.0], [2e5, 0.0, 0.0]])
  mesh = TriangleMesh(vertices=vertices, faces=np.array([[0, 1, 2]]))
  _, weights, _ = basis_utils.barycentric_coordinates(mesh.vertices, mesh.faces, np.array([[1.9e5, 1e3, 0.0]]))
  np.testing.assert_array_equal(weights, [[0.0, 0.0, 1.0]])


def _equilateral(radius: float) -> np.ndarray:
  """An equilateral triangle in the plane z = 0, with circumcentre at the origin and the given circumradius: vertices at
  90°, 210° and 330°, so that its edge between the last two is the line y = -radius / 2."""
  angles = np.deg2rad([90.0, 210.0, 330.0])
  return np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(3)])


def test_circumcircle_distances_are_in_circumradii():
  """The distance from the circumcentre to the projection of each point onto its triangle's plane, in circumradii: 0 at
  the centre, 1 at a vertex and on the circumcircle beyond an edge, 2 at twice the circumradius; a point above the
  plane counts as its projection, and a degenerate triangle (no circumcircle) gives NaN."""
  radius = 1e5
  points = np.array([[0.0, 0.0, 0.0], [0.0, radius, 0.0], [0.0, -radius, 0.0], [2 * radius, 0.0, 0.0], [0, 0, 5e4]])
  triangles = np.repeat(_equilateral(radius)[None], len(points), axis=0)
  np.testing.assert_allclose(basis_utils.circumcircle_distances(triangles, points), [0, 1, 1, 2, 0], atol=1e-12)
  degenerate = np.array([[[0.0, 0.0, 0.0], [1e5, 0.0, 0.0], [2e5, 0.0, 0.0]]])
  assert np.isnan(basis_utils.circumcircle_distances(degenerate, np.zeros((1, 3)))).all()


def test_decoder_leaves_out_points_far_from_the_mesh():
  """A point inside a face keeps its 3 edges and barycentric weights; a point beyond the mesh's edge but within
  `circumradius_factor` circumradii of its face's circumcentre keeps the clamped weights of the closest point on that
  edge (here its midpoint); a farther one (e.g. in a basin that the mesh leaves out) gets no edges, unless the factor is
  infinite."""
  radius = 1e5
  mesh = TriangleMesh(vertices=_equilateral(radius), faces=np.array([[0, 1, 2]]))
  points = np.array([[0.0, 0.0, 0.0], [0.0, -0.8 * radius, 0.0], [0.0, -2 * radius, 0.0]])
  decoder = model_graphs.decoder(mesh, points, 1.5)
  np.testing.assert_array_equal(decoder.receivers, [0, 0, 0, 1, 1, 1])
  np.testing.assert_array_equal(decoder.senders, [0, 1, 2, 0, 1, 2])
  assert decoder.weights is not None
  np.testing.assert_allclose(decoder.weights.reshape(-1, 3), [[1 / 3] * 3, [0.0, 0.5, 0.5]], atol=1e-12)
  np.testing.assert_array_equal(model_graphs.decoder(mesh, points, np.inf).receivers, np.repeat([0, 1, 2], 3))


@pytest.mark.parametrize("faces", [[[0, 1, 2], [0, 3, 4]], [[0, 3, 4], [0, 1, 2]]], ids=["large first", "small first"])
@pytest.mark.parametrize(("distance", "face"), [(1e4, {0, 1, 2}), (1e3, {0, 3, 4})], ids=["10 km", "1 km"])
def test_decoder_breaks_ties_within_the_cutoff_by_the_smallest_face(faces, distance, face):
  """A point outside the mesh whose closest point is a vertex shared by a large and a small face is equally close to
  both, and the closest-face query returns the small one whatever the order of the faces. At 10 km from the vertex the
  point lies beyond the small face's cutoff (1.58 circumradii) but within the large one's (1.05): it is kept, decoded
  from the large face (before, whether it was kept depended on the face the query returned). At 1 km it is within
  both, and the small face is taken: the model's decoder edges come from all 3 vertices, so a large face would add long
  edges. Either way the weight is 1 on the shared vertex."""
  vertices = np.array([[0.0, 0.0, 0.0], [2e5, 0.0, 0.0], [0.0, 2e5, 0.0], [0.0, -2e4, 0.0], [2e4, -2e4, 0.0]])
  mesh = TriangleMesh(vertices=vertices, faces=np.array(faces))
  point = np.array([[-distance, 0.0, 0.0]])
  query_face, _, _ = basis_utils.barycentric_coordinates(mesh.vertices, mesh.faces, point)
  assert set(mesh.faces[query_face[0]]) == {0, 3, 4}
  decoder = model_graphs.decoder(mesh, point, 1.5)
  np.testing.assert_array_equal(decoder.receivers, [0, 0, 0])
  assert set(decoder.senders) == face and decoder.weights is not None
  np.testing.assert_allclose(decoder.weights[decoder.senders == 0], 1.0)
  np.testing.assert_allclose(decoder.weights[decoder.senders != 0], 0.0)


def test_decoded_grid_mask_is_the_grid_points_with_decoder_edges(mask):
  """The decoded grid mask holds the grid points that receive decoder edges from the finest mesh, on the (lat, lon)
  grid: the points left out of the loss are those the decoder leaves out (and those outside the grid mask)."""
  graphs = model_graphs.build([icosahedral_mesh.get_multi_mesh_data(2)], Grid(lat=LAT, lon=LON, mask=mask), 0.6, 1.5)
  np.testing.assert_array_equal(graphs.decoded_grid_mask(), mask)
  decoder = graphs.decoders[0]
  kept = decoder.receivers != 5
  assert decoder.weights is not None
  partial = model_graphs.Bipartite(
    senders=decoder.senders[kept], receivers=decoder.receivers[kept], weights=decoder.weights[kept]
  )
  expected = mask.copy()
  expected.reshape(-1)[graphs.grid_points[5]] = False
  np.testing.assert_array_equal(dataclasses.replace(graphs, decoders=[partial]).decoded_grid_mask(), expected)


def test_build_connects_every_pair_of_consecutive_levels(mask):
  """A model on a hierarchy has, per mesh, an encoder from the level below (the grid nodes, the unmasked points, for
  mesh 0; the finer mesh's vertices otherwise) and a decoder back to it with 3 edges per receiver; every sender and
  receiver is a node of its level."""
  meshes = [icosahedral_mesh.get_multi_mesh_data(3), icosahedral_mesh.get_multi_mesh_data(1)]
  graphs = model_graphs.build(meshes, Grid(lat=LAT, lon=LON, mask=mask), 0.6, 1.5)
  assert graphs.num_levels == 2 and len(graphs.encoders) == len(graphs.decoders) == 2
  np.testing.assert_array_equal(graphs.grid_points, np.flatnonzero(mask))
  lower_sizes = [int(mask.sum()), len(meshes[0].mesh_graph.vertices)]
  for level, (encoder, decoder) in enumerate(zip(graphs.encoders, graphs.decoders, strict=True)):
    upper = len(meshes[level].mesh_graph.vertices)
    assert encoder.weights is None and len(encoder.senders) > 0
    assert encoder.senders.max() < lower_sizes[level] and encoder.receivers.max() < upper
    assert decoder.weights is not None and decoder.senders.max() < upper
    np.testing.assert_array_equal(decoder.receivers, np.repeat(np.arange(lower_sizes[level]), 3))
    np.testing.assert_allclose(decoder.weights.reshape(-1, 3).sum(axis=1), 1.0)


def test_encoder_edges_are_the_points_within_the_radius_of_each_vertex(mask):
  """The encoder connects a grid node to a mesh vertex exactly when their distance (straight line) is at most the
  fraction of the longest triangle edge at the vertex; edges are sorted by receiver, then sender."""
  mesh = icosahedral_mesh.get_multi_mesh_graph(2)
  grid = Grid(lat=LAT, lon=LON, mask=mask)
  points = model_graphs.grid_node_positions(grid)
  encoder = model_graphs.encoder(points, mesh, 0.6)
  radius = 0.6 * longest_incident_edges(mesh.vertices, mesh.faces)
  distances = np.linalg.norm(points[:, None, :] - mesh.vertices[None, :, :], axis=-1)
  expected_receivers, expected_senders = np.nonzero((distances <= radius[None, :]).T)
  np.testing.assert_array_equal(encoder.receivers, expected_receivers)
  np.testing.assert_array_equal(encoder.senders, expected_senders)


def test_grid_nodes_are_the_unmasked_points_from_float32_coordinates(mask):
  """The grid nodes are the unmasked points in row-major order, positioned from the float32 coordinates the model
  uses."""
  lat = np.array([0.1, 10.1], np.float64)
  lon = np.array([0.1, 20.1, 40.1], np.float64)
  small = np.array([[True, False, True], [False, True, True]])
  positions = model_graphs.grid_node_positions(Grid(lat=lat, lon=lon, mask=small))
  assert positions.shape == (4, 3)
  node_lat, node_lon = cartesian_to_lat_lon(positions)
  np.testing.assert_allclose(node_lat, np.array([0.1, 0.1, 10.1, 10.1], np.float32), atol=1e-6)
  np.testing.assert_allclose(node_lon, np.array([0.1, 40.1, 20.1, 40.1], np.float32), atol=1e-6)


def test_a_model_needs_a_mesh(mask):
  """Building the graphs of no mesh is an error."""
  with pytest.raises(ValueError, match="at least one mesh"):
    model_graphs.build([], Grid(lat=LAT, lon=LON, mask=mask), 0.6, 1.5)
