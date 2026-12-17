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
"""Structure of the graphs: node and edge counts and degrees of every graph, connected components and shortest paths
of the processors, coverage of each pair of levels.

Components and shortest paths (breadth-first searches) are scipy's `csgraph`; degrees and coverage are numpy counts.
Betweenness and closeness are not computed: on a connected graph of N nodes with mean shortest path length L, the
average normalized betweenness is exactly (L − 1) / (N − 2) and the average closeness about 1 / L.
"""

from typing import Any

import numpy as np
import scipy.sparse
from scipy.sparse import csgraph

from mobydick.graph_statistics.graphs import Graph
from mobydick.graph_statistics.quantities import described, fraction, summarize
from mobydick.graph_statistics.squashed import adjacency
from mobydick.graphs.mesh import reverse_is_missing


def node_counts(graph: Graph) -> dict[str, Any]:
  """Sizes of the sender and receiver node sets and the number of edges."""
  return {
    "sender_nodes": described(f"Nodes of the sender set ({graph.sender_nodes.name})", graph.sender_nodes.size),
    "receiver_nodes": described(f"Nodes of the receiver set ({graph.receiver_nodes.name})", graph.receiver_nodes.size),
    "edges": described("Directed edges", len(graph.senders)),
  }


def encoder_statistics(graph: Graph) -> dict[str, Any]:
  """Node and edge counts and the degrees of the senders and receivers.

  Degrees count every node of a set, also those without edges (degree 0): for the grid -> mesh encoder these are the
  unmasked points out of reach of every mesh vertex, and the mesh vertices over land.
  """
  out_degree = np.bincount(graph.senders, minlength=graph.sender_nodes.size)
  in_degree = np.bincount(graph.receivers, minlength=graph.receiver_nodes.size)
  return {
    **node_counts(graph),
    "sender_out_degree": described("Edges per sender node, also nodes without edges", summarize(out_degree)),
    "receiver_in_degree": described("Edges per receiver node, also nodes without edges", summarize(in_degree)),
  }


def decoder_statistics(graph: Graph) -> dict[str, Any]:
  """Node and edge counts."""
  return node_counts(graph)


# Sources searched at once: each search gives a row of hops to every node of the graph (float64), so 64 rows of a
# 700,000-node mesh take 360 MB.
SOURCES_PER_SEARCH = 64


def sample_sources(nodes: np.ndarray, num_sources: int, rng: np.random.Generator) -> np.ndarray:
  """The sources of the path metrics of a component: all its nodes (exact values) if `num_sources` is 0 or at least
  their number, else `num_sources` of them sampled without replacement."""
  if num_sources == 0 or num_sources >= len(nodes):
    return nodes
  return rng.choice(nodes, num_sources, replace=False)


def _hops(graph: scipy.sparse.csr_array, sources: np.ndarray, nodes: np.ndarray) -> np.ndarray:
  """Hops of the shortest paths from `sources` (rows) to `nodes` (columns) in the undirected `graph`."""
  return csgraph.shortest_path(graph, directed=False, unweighted=True, indices=sources)[:, nodes]


def path_statistics(graph: scipy.sparse.csr_array, nodes: np.ndarray, sources: np.ndarray) -> dict[str, Any]:
  """Diameter and shortest path lengths (hops) of the connected component `nodes` (sorted) of `graph`, an adjacency
  matrix read as undirected.

  One breadth-first search runs from every source: all nodes of the component (exact), or a sample of them
  (`sample_sources`). When sampling:
  - the shortest path lengths are those from the sources to every other node of the component;
  - the diameter is a lower bound: the largest eccentricity (distance to the farthest node) of the sources, improved
    by one more search from the farthest node found (a 2-sweep), which on mesh-like graphs is close to the diameter.
  """
  exact = len(sources) == len(nodes)
  lengths, diameter, farthest = [], 0, int(sources[0])
  for start in range(0, len(sources), SOURCES_PER_SEARCH):
    hops = _hops(graph, sources[start : start + SOURCES_PER_SEARCH], nodes)
    lengths.append(hops[hops > 0])
    eccentricity = hops.max(axis=1)
    source = int(eccentricity.argmax())
    if eccentricity[source] > diameter:
      diameter, farthest = int(eccentricity[source]), int(nodes[hops[source].argmax()])
  if not exact:
    diameter = max(diameter, int(_hops(graph, np.array([farthest]), nodes).max()))
  return {
    "nodes": described("Nodes of the component", len(nodes)),
    "sources": described("Nodes from which shortest paths are computed (all nodes: exact values)", len(sources)),
    "diameter": described(
      "Longest shortest path (hops); when sampling, a lower bound: the largest eccentricity of the sources and of the "
      "node farthest from them",
      diameter,
    ),
    "diameter_exact": described("The diameter is exact (paths from all nodes)", exact),
    "shortest_path_length": described(
      "Hops of the shortest paths from the sources to the other nodes of the component",
      summarize(np.concatenate(lengths)),
    ),
  }


def processor_statistics(graph: Graph, num_sources: int, rng: np.random.Generator) -> dict[str, Any]:
  """Structure of a mesh graph: degrees, density, one-way edges, connected components, and the path metrics of the
  largest component.

  Paths are computed on the undirected graph: the processor's edges go both ways (`mobydick.graphs.mesh.faces_to_edges`), which
  `edges_without_reverse` = 0 confirms.
  """
  num_nodes = graph.sender_nodes.size
  num_edges = len(graph.senders)
  matrix = adjacency(graph)
  num_components, labels = csgraph.connected_components(matrix, directed=False)
  sizes = np.bincount(labels, minlength=num_components)
  largest = None
  if num_nodes and sizes.max() > 1:
    # Sorted, so that sampling is reproducible.
    nodes = np.flatnonzero(labels == sizes.argmax())
    largest = path_statistics(matrix, nodes, sample_sources(nodes, num_sources, rng))
  return {
    "nodes": described("Mesh vertices", num_nodes),
    "edges": described("Directed edges", num_edges),
    "density": described(
      "Directed edges / (nodes × (nodes − 1))", num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0.0
    ),
    "edges_without_reverse": described(
      "Directed edges whose reverse is missing (0 since mobydick.graphs.mesh.faces_to_edges adds the reverses of boundary "
      "edges, Nov 2026)",
      int(reverse_is_missing(graph.senders, graph.receivers, num_nodes).sum()),
    ),
    "out_degree": described("Edges sent per node", summarize(np.bincount(graph.senders, minlength=num_nodes))),
    "connected_components": described("Connected components of the undirected graph", int(num_components)),
    "isolated_nodes": described("Nodes without edges", int((sizes == 1).sum())),
    "largest_component": described(
      "Path metrics of the largest connected component (null: no component of more than one node)", largest
    ),
  }


def coverage(encoder: Graph, decoder: Graph) -> dict[str, Any]:
  """Nodes of a level and of the next coarser one connected to each other by the encoder, the decoder or both.

  `lower` is the finer level (the grid's unmasked points, or a mesh), `upper` the coarser mesh. A lower node is useful
  in both directions only if it is in both graphs: e.g. an ocean point without encoder edges is predicted but never
  read. An upper node in neither graph exchanges nothing with the lower level (e.g. a vertex over land).
  """
  lower, upper = encoder.sender_nodes, encoder.receiver_nodes
  lower_encoder, lower_decoder = np.zeros(lower.size, bool), np.zeros(lower.size, bool)
  upper_encoder, upper_decoder = np.zeros(upper.size, bool), np.zeros(upper.size, bool)
  lower_encoder[encoder.senders] = True
  lower_decoder[decoder.receivers] = True
  upper_encoder[encoder.receivers] = True
  upper_decoder[decoder.senders] = True
  return {
    "lower": lower.name,
    "upper": upper.name,
    "lower_in_encoder": described(
      f"Nodes of {lower.name} sending encoder edges to {upper.name}", fraction(lower_encoder)
    ),
    "lower_in_decoder": described(
      f"Nodes of {lower.name} receiving decoder edges from {upper.name}", fraction(lower_decoder)
    ),
    "lower_in_both": described(
      f"Nodes of {lower.name} in the encoder and the decoder", fraction(lower_encoder & lower_decoder)
    ),
    "upper_in_encoder": described(
      f"Nodes of {upper.name} receiving encoder edges from {lower.name}", fraction(upper_encoder)
    ),
    "upper_in_decoder": described(
      f"Nodes of {upper.name} sending decoder edges to {lower.name}", fraction(upper_decoder)
    ),
    "upper_in_either": described(
      f"Nodes of {upper.name} in the encoder or the decoder", fraction(upper_encoder | upper_decoder)
    ),
  }
