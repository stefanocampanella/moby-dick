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
"""All statistics of a model's graphs (`compute`) and those of one graph (`graph_statistics`)."""

import logging
from typing import Any

import numpy as np

from mobydick.graph_statistics import geometry, regions, squashed, structure
from mobydick.graph_statistics.config import GraphStatisticsConfig, RegionsConfig, undefined_regions
from mobydick.graph_statistics.graphs import Graph, graph_list
from mobydick.graph_statistics.quantities import described, summarize
from mobydick.graphs.model_graphs import ModelGraphs

logger = logging.getLogger(__name__)


def graph_statistics(graph: Graph, config: GraphStatisticsConfig, rng: np.random.Generator) -> dict[str, Any]:
  """The statistics of one graph: those of its kind (`structure`, plus the triangle quality of a processor's mesh),
  and the geodesic edge lengths."""
  stats: dict[str, Any] = {
    "kind": graph.kind,
    "senders": graph.sender_nodes.name,
    "receivers": graph.receiver_nodes.name,
  }
  if graph.kind == "encoder":
    stats.update(structure.encoder_statistics(graph))
  elif graph.kind == "decoder":
    stats.update(structure.decoder_statistics(graph))
  else:
    assert graph.mesh is not None
    stats.update(structure.processor_statistics(graph, config.num_sources, rng))
    stats["triangles"] = geometry.triangle_statistics(
      graph.mesh, config.quality_targets, config.small_component_max_faces, graph.name
    )
  stats["edge_length_km"] = described(
    "Geodesic edge lengths on the WGS84 ellipsoid (km)", summarize(geometry.edge_lengths_km(graph))
  )
  return stats


def compute(
  model_graphs: ModelGraphs, config: GraphStatisticsConfig, regions_config: RegionsConfig | None = None
) -> dict[str, Any]:
  """The statistics of every graph (by name, in data-flow order), the coverage of every pair of levels and the
  squashed grid-to-grid graph, and the connectivity of the basins of `config.basin_connections` (regions from
  `regions_config`); `model_graphs` are those of `config.graph`, read."""
  if len(config.message_passing_steps) != 2 * model_graphs.num_levels - 1:
    raise ValueError(
      f"message_passing_steps has {len(config.message_passing_steps)} numbers, not the "
      f"{2 * model_graphs.num_levels - 1} of a V-cycle over {model_graphs.num_levels} meshes"
    )
  regions_config = regions_config or RegionsConfig()
  if missing := undefined_regions(config, regions_config):
    raise ValueError(f"Basin connections refer to undefined regions: {missing}")
  graphs = graph_list(model_graphs)
  # One generator for all components of all processors: the sampled sources depend only on the seed.
  rng = np.random.default_rng(config.seed)
  results: dict[str, Any] = {"graphs": {}, "coverage": []}
  for graph in graphs:
    results["graphs"][graph.name] = graph_statistics(graph, config, rng)
  # Each encoder lower -> upper has a decoder upper -> lower.
  decoders = {(g.receiver_nodes.name, g.sender_nodes.name): g for g in graphs if g.kind == "decoder"}
  for encoder in (g for g in graphs if g.kind == "encoder"):
    decoder = decoders[(encoder.sender_nodes.name, encoder.receiver_nodes.name)]
    results["coverage"].append(structure.coverage(encoder, decoder))
  # A generator of its own: the sampled grid nodes do not depend on the processors' samples.
  squashed_rng = np.random.default_rng([config.seed, 1])
  grid_nodes = graphs[0].sender_nodes.size
  sampled = squashed_rng.choice(grid_nodes, min(config.squashed.num_sources, grid_nodes), replace=False)
  steps = list(config.message_passing_steps)
  # The sparse matrices of every graph, built once for the squashed graph and the basins.
  operations = squashed.graph_operations(graphs)
  results["squashed"] = squashed.squashed_statistics(
    graphs, steps, sampled, config.squashed.max_targets, config.squashed.batch_size, squashed_rng, operations
  )
  grid_nodes = graphs[0].sender_nodes
  polygons = regions_config.polygons()
  results["basin_connections"] = []
  for connection in config.basin_connections:
    basin, ocean = (regions.in_region(grid_nodes, polygons[name]) for name in (connection.basin, connection.ocean))
    results["basin_connections"].append(
      squashed.basin_connectivity(
        graphs,
        steps,
        connection.basin,
        basin,
        connection.ocean,
        ocean,
        config.squashed.max_steps_to_connect,
        operations,
      )
    )
  return results
