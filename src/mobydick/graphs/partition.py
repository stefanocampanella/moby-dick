# SPDX-FileCopyrightText: 2027 Stefano Campanella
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
"""Parts of the graphs of a model that give the predictions of some grid nodes on their own.

Each grid node belongs to one part, which has every node and edge that its predictions depend on, found by following the
edges back from them: decoder, message passing steps along the V-cycle, encoders. The nodes that a part has besides those
decoded for its own grid nodes are the halo of X-MeshGraphNet (https://arxiv.org/abs/2411.17164), which takes as many hops
as there are steps; here the hops of the coarser meshes are longer, and counting them would not do.

Nodes that the grid has not reached yet count too: they send messages made from their positions."""

import dataclasses
import itertools
import logging

import numpy as np
import pymetis
from scipy import sparse

from mobydick.graphs.mesh import MeshGraph
from mobydick.graphs.model_graphs import ModelGraphs

logger = logging.getLogger(__name__)

# The axis of the device mesh along which a group of devices shares the windows, each with a part of the graphs.
SPACE_AXIS = "space"


@dataclasses.dataclass(frozen=True, eq=False)
class Part:
  """Nodes and edges of a `ModelGraphs`, as sorted indices into its arrays. A receiver has all of its edges or none."""

  outputs: np.ndarray  # The grid nodes that belong to the part.
  grid_nodes: np.ndarray  # Those and the ones their predictions depend on.
  mesh_nodes: list[np.ndarray]  # Of each mesh, as the edges below.
  processor_edges: list[np.ndarray]
  encoder_edges: list[np.ndarray]
  decoder_edges: list[np.ndarray]


def partition(graphs: ModelGraphs, cycle_steps: tuple[int, ...], num_parts: int) -> list[Part]:
  """The parts of a model with `cycle_steps` message passing steps along its V-cycle (`LeviathanConfig.cycle_steps`). The finest
  mesh is cut, and a grid node goes to the part of the vertex that weighs most in its decoder."""
  if len(cycle_steps) != 2 * graphs.num_levels - 1:
    raise ValueError(f"{graphs.num_levels} meshes need {2 * graphs.num_levels - 1} numbers of steps, not {cycle_steps}")
  decoder = graphs.decoders[0]
  assert decoder.weights is not None
  order = np.argsort(decoder.receivers, kind="stable").reshape(-1, 3)  # 3 edges for each node that has them.
  heaviest = order[np.arange(len(order)), decoder.weights[order].argmax(axis=1)]
  # Grid nodes that are not decoded from the mesh depend on their own input only: any part will do.
  grid_parts = np.arange(len(graphs.grid_points)) % num_parts
  grid_parts[decoder.receivers[heaviest]] = cut_mesh(graphs.meshes[0].mesh_graph, num_parts)[decoder.senders[heaviest]]

  # Matrices [num_receivers, num_senders] of the edges, those between two levels by the finer one: the grid, mesh 0, ...
  sizes = [len(graphs.grid_points), *(len(mesh.mesh_graph.vertices) for mesh in graphs.meshes)]
  matrices = _Matrices(
    processors=[_matrix(*mesh.mesh_graph.edges, (n, n)) for mesh, n in zip(graphs.meshes, sizes[1:], strict=True)],
    encoders=[
      _matrix(edges.senders, edges.receivers, (coarse, fine))
      for edges, (fine, coarse) in zip(graphs.encoders, itertools.pairwise(sizes), strict=True)
    ],
    decoders=[
      _matrix(edges.senders, edges.receivers, (fine, coarse))
      for edges, (fine, coarse) in zip(graphs.decoders, itertools.pairwise(sizes), strict=True)
    ],
  )
  parts = [_trace(graphs, matrices, cycle_steps, grid_parts == part) for part in range(num_parts)]
  for number, part in enumerate(parts):
    shares = ", ".join(
      f"{len(nodes) / size:.1%} of the vertices of mesh {level}"
      for level, (nodes, size) in enumerate(zip(part.mesh_nodes, sizes[1:], strict=True))
    )
    logger.info(f"Part {number}: {len(part.outputs)} grid nodes, whose predictions depend on {shares}")
  return parts


def cut_mesh(mesh: MeshGraph, num_parts: int) -> np.ndarray:
  """The part of each vertex: regions of about as many vertices, whose borders cross few edges, as METIS cuts them
  (https://doi.org/10.1137/S1064827595287997). Always the same for a mesh: each process of a run makes them on its own."""
  senders, receivers = mesh.edges
  starts = np.concatenate([[0], np.cumsum(np.bincount(senders, minlength=len(mesh.vertices)))])
  neighbours = receivers[np.argsort(senders, kind="stable")]
  _, parts = pymetis.part_graph(num_parts, adjacency=pymetis.CSRAdjacency(starts.tolist(), neighbours.tolist()))
  return np.asarray(parts)


@dataclasses.dataclass(frozen=True)
class _Matrices:
  processors: list[sparse.csr_array]
  encoders: list[sparse.csr_array]
  decoders: list[sparse.csr_array]


def _matrix(senders: np.ndarray, receivers: np.ndarray, shape: tuple[int, int]) -> sparse.csr_array:
  return sparse.csr_array((np.ones(len(senders), np.float32), (receivers, senders)), shape=shape)


def _senders(matrix: sparse.csr_array, receivers: np.ndarray) -> np.ndarray:
  """The nodes with an edge to any of the `receivers` (both boolean arrays over the nodes)."""
  return (receivers.astype(np.float32) @ matrix) > 0


def _trace(graphs: ModelGraphs, matrices: _Matrices, cycle_steps: tuple[int, ...], owned: np.ndarray) -> Part:
  """Follows the V-cycle back from the predictions of the `owned` grid nodes (a boolean array): up the meshes, then down."""
  coarsest = graphs.num_levels - 1
  nodes: list[np.ndarray] = []  # Of each mesh, those needed so far.
  updated: list[np.ndarray] = []  # Those of them that some step has to update.
  decoded = [owned]  # Of the grid and each mesh, those that the next coarser level corrects.

  def before_steps(level: int, num_steps: int) -> None:
    for _ in range(num_steps):
      updated[level] = updated[level] | nodes[level]
      nodes[level] = nodes[level] | _senders(matrices.processors[level], nodes[level])

  for level in range(graphs.num_levels):
    nodes.append(_senders(matrices.decoders[level], decoded[level]))
    updated.append(np.zeros_like(nodes[level]))
    before_steps(level, cycle_steps[-1 - level])
    if level < coarsest:
      decoded.append(nodes[level])
  for level in reversed(range(coarsest)):
    nodes[level] = nodes[level] | _senders(matrices.encoders[level + 1], nodes[level + 1])
    before_steps(level, cycle_steps[level])

  return Part(
    outputs=np.flatnonzero(owned),
    grid_nodes=np.flatnonzero(owned | _senders(matrices.encoders[0], nodes[0])),
    mesh_nodes=[np.flatnonzero(needed) for needed in nodes],
    processor_edges=[
      np.flatnonzero(receivers[mesh.mesh_graph.edges[1]])
      for receivers, mesh in zip(updated, graphs.meshes, strict=True)
    ],
    encoder_edges=[
      np.flatnonzero(receivers[edges.receivers]) for receivers, edges in zip(nodes, graphs.encoders, strict=True)
    ],
    decoder_edges=[
      np.flatnonzero(receivers[edges.receivers]) for receivers, edges in zip(decoded, graphs.decoders, strict=True)
    ],
  )
