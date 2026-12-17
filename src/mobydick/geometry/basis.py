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
"""The closest face of a triangular mesh to points, with the barycentric coordinates of the closest point, and how far
the points are from the faces' circumcircles: the decoder edges and weights of `mobydick.graphs.model_graphs`."""

import logging

import numpy as np
import trimesh

logger = logging.getLogger(__name__)


def barycentric_coordinates(
  vertices: np.ndarray, faces: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The face of the mesh closest to each point, the barycentric coordinates of the closest point in it, and the
  distance to it (0 for points on the mesh).

  Args:
    vertices: Vertices of the triangular mesh [num_vertices, 3], e.g. in metres.
    faces: Its faces [num_faces, 3], indices of the vertices.
    points: Points [num_points, 3], in the coordinates of the vertices.

  Returns:
    Face indices [num_points], non-negative weights of the face's three vertices, in the order of `faces`, summing
    to 1 [num_points, 3], and distances [num_points] in the units of the coordinates.
  """
  # Without processing, trimesh keeps the order of the faces (it would merge vertices and drop degenerate faces).
  surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
  closest, distances, face_indices = trimesh.proximity.closest_point(surface, points)
  # Degenerate faces divide by zero (handled below).
  with np.errstate(divide="ignore", invalid="ignore"):
    weights = trimesh.triangles.points_to_barycentric(vertices[faces[face_indices]], closest)
  # A closest point on an edge or a vertex can get weights a rounding error below zero.
  weights = np.clip(weights, 0.0, None)
  weights /= weights.sum(axis=1, keepdims=True)
  # A degenerate face (zero area) has no barycentric coordinates (NaN): all the weight on its vertex nearest the point.
  if not (finite := np.isfinite(weights).all(axis=1)).all():
    rows = np.flatnonzero(~finite)
    corners = vertices[faces[face_indices[rows]]]
    nearest = np.linalg.norm(corners - points[rows, None, :], axis=-1).argmin(axis=1)
    weights[rows] = np.eye(3)[nearest]
    logger.warning(f"{len(rows)} point(s) closest to degenerate faces: weight 1 on the face's nearest vertex")
  return np.asarray(face_indices), weights, np.asarray(distances)


def circumcircle_distances(triangles: np.ndarray, points: np.ndarray) -> np.ndarray:
  """Distance from the circumcentre of each triangle to the orthogonal projection of its point onto the triangle's
  plane, in circumradii: at most 1 when the projection lies in the triangle (a triangle lies in its circumcircle).
  NaN for a degenerate triangle (no circumcircle).

  Args:
    triangles: Vertices of the triangles [num_points, 3, 3].
    points: One point per triangle [num_points, 3], in the coordinates of the triangles.
  """
  a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
  ab, ac = b - a, c - a
  normal = np.cross(ab, ac)
  squared_normal = np.einsum("ij,ij->i", normal, normal)[:, None]
  with np.errstate(divide="ignore", invalid="ignore"):
    # The circumcentre relative to a (https://en.wikipedia.org/wiki/Circumcircle#Higher_dimensions).
    centre = (
      np.einsum("ij,ij->i", ac, ac)[:, None] * np.cross(normal, ab)
      + np.einsum("ij,ij->i", ab, ab)[:, None] * np.cross(ac, normal)
    ) / (2 * squared_normal)
    offset = points - a
    projected = offset - np.einsum("ij,ij->i", offset, normal)[:, None] / squared_normal * normal
    return np.linalg.norm(projected - centre, axis=1) / np.linalg.norm(centre, axis=1)
