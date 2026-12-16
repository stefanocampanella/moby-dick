# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2024 Stefano Campanella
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
# Modified by Stefano Campanella for the ocean version of GraphCast; the changes are in the git history.
"""A predictor that runs multiple graph neural networks on mesh data.

It learns to interpolate between the grid and the mesh nodes, with the loss
and the rollouts ultimately computed at the grid level.

It uses ideas similar to those in Keisler (2022):

Reference:
  https://arxiv.org/pdf/2202.07575.pdf

It assumes data across time and level is stacked, and operates only operates in
a 2D mesh over latitudes and longitudes.
"""

import dataclasses
import logging
from collections.abc import Callable
from typing import Any

import chex
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import xarray

from mobydick.geometry.gis import (
  cartesian_to_lat_lon,
)
from mobydick.gnn import deep_typed_graph_net, typed_graph
from mobydick.graphs.model_graphs import ModelGraphs
from mobydick.leviathan import features as model_utils
from mobydick.leviathan.features import Embedder
from mobydick.predictors import base as predictor_base
from mobydick.predictors import losses
from mobydick.task import TaskConfig
from mobydick.xarray_utils import xarray_jax

logger = logging.getLogger(__name__)

# The list of all variables, see: https://github.com/inogs/arco-ocean/blob/main/README.md
ALL_VOLUME_VARS = (
  "thetao",
  "so",
  "uo",
  "vo",
  "glorys_mask",
)
ALL_SURFACE_VARS = (
  "10u",
  "10v",
  "2d",
  "2t",
  "deptho",
  "dis24",
  "z",
  "glofas_mask",
  "i10fg",
  "lsm",
  "mlotst",
  "siconc",
  "sithick",
  "sp",
  "ssrd",
  "strd",
  "tp",
  "uparea",
  "usi",
  "swh",
  "mwd",
  "usd",
  "vsd",
  "vsi",
  "swp",
  "waverys_deptho",
  "waverys_mask",
  "zos",
)
TARGET_VARS = (
  "zos",
  "mlotst",
  "thetao",
  "siconc",
  "sithick",
  "so",
  "uo",
  "usi",
  "vo",
  "vsi",
)
EXTERNAL_FORCING_VARS = (
  "10u",
  "10v",
  "2d",
  "2t",
  "dis24",
  "sp",
  "ssrd",
  "strd",
  "tp",
  "swh",
)
GENERATED_FORCING_VARS = (
  "year_progress_sin",
  "year_progress_cos",
)
FORCING_VARS = EXTERNAL_FORCING_VARS + GENERATED_FORCING_VARS
STATIC_VARS = (
  "deptho",
  "z",
  "glofas_mask",
  "glorys_mask",
  "lsm",
  "uparea",
  "waverys_deptho",
  "waverys_mask",
)
ALL_VARS = TARGET_VARS + FORCING_VARS + STATIC_VARS
LEVELS_10 = (0, 4, 8, 12, 16, 20, 24, 28, 32, 34)


# GraphCast includes the forcings within the input variables, but we do not.
# Conceptually, the distinction between inputs, forcings and targets is given by
#
#              +-------+-----------+
#              | past  |  future   |
#  +-----------+-------+-----------+
#  | predictor | inputs | forcings |
#  +-----------+-------+-----------+
#  | predicted |  //   |  targets  |
#  +-----------+-------+-----------+
#
# Hence, the inputs are TARGET_VARS + STATIC_VARS, and not TARGET_VARS + FORCING_VARS + STATIC_VARS as in GraphCast.
DEFAULT_TASK = TaskConfig(
  input_variables=TARGET_VARS + STATIC_VARS,
  target_variables=TARGET_VARS,
  forcing_variables=FORCING_VARS,
  levels=LEVELS_10,
  input_duration="2D",
)


# TODO: In current experiments the value of latent_size, gnn_msg_steps, etc. has been copied from ModelConfig.
#   Are there more sensible choice of values for these quantities, given the differences from the original GraphCast implementation?
@dataclasses.dataclass(frozen=True, eq=True, repr=True)
class ModelConfig:
  """Settings of the Leviathan architecture, frozen and saved with the model.

  Properties:
    gnn_msg_steps: How many Graph Network message passing steps to do.
    latent_size: How many latent features to include in the various MLPs.
    hidden_layers: How many hidden layers for each MLP.
    mesh2grid_edge_normalization_factor: Allows explicitly controlling edge
        normalization for mesh2grid edges. If None, defaults to max edge length.
        This supports using pre-trained model weights with a different graph
        structure to what it was trained on.
    level_weights_coord: Coordinate along the level dimension from which the loss weights of the levels are computed
        (losses.normalized_level_weights): linear in it, summing to 1.
    level_weights_decreasing: Whether the level weights decrease as the coordinate grows (deeper levels weigh less).
    architecture: Name of the model in `mobydick.models.MODELS`, saved with the model.
  """

  latent_size: int
  gnn_msg_steps: int
  hidden_layers: int
  mesh2grid_edge_normalization_factor: float | None = None
  per_variable_weights: dict | None = None
  level_weights_coord: str = "depth"
  level_weights_decreasing: bool = True
  architecture: str = "leviathan"


@dataclasses.dataclass(frozen=True, eq=True, repr=True)
class CheckPoint:
  """A saved model: its settings and parameters. The graphs it was trained on are in their graph file, which loading
  the model needs as well."""

  model_config: ModelConfig
  task_config: TaskConfig
  description: str
  license: str
  params: dict[str, dict[str, Any]]


# # TODO: add parameters documentation
@dataclasses.dataclass(repr=True)
class Leviathan(hk.Module, predictor_base.Predictor):
  """Leviathan predictor: an encoder-processor-decoder graph neural network derived from GraphCast.

  The model works on the graphs of a graph file (`mobydick.graphs.graph_file`, one mesh), with:
  * Mesh nodes: nodes for the vertices of the mesh.
  * Grid nodes: nodes for the unmasked points of the grid (masked points predict zero).
  * Nodes: When referring to just "nodes", this means the joint set of
    both mesh nodes, concatenated with grid nodes.

  The model works with 3 graphs:
  * Grid2Mesh graph: Graph that contains all nodes. This graph is strictly
    bipartite with edges going from grid nodes to mesh nodes using a
    radius query. The grid2mesh_gnn will operate in this graph. The output
    of this stage will be a latent representation for the mesh nodes, and a
    latent representation for the grid nodes.
  * Mesh graph: Graph that contains mesh nodes only. The mesh_gnn will
    operate in this graph. It will update the latent state of the mesh nodes
    only.
  * Mesh2Grid graph: Graph that contains all nodes. This graph is strictly
    bipartite with edges going from mesh nodes to grid nodes such that each grid
    nodes is connected to the 3 vertices of the closest mesh triangle. The mesh2grid_gnn will operate in this graph. It will
    process the updated latent state of the mesh nodes, and the latent state
    of the grid nodes, to produce the final output for the grid nodes.

  The model is built on top of `TypedGraph`s so the different types of nodes and
  edges can be stored and treated separately.

  """

  _model_config: ModelConfig
  _task_config: TaskConfig
  _graphs: ModelGraphs
  _remat: bool = False
  _policy: Callable[..., bool] | None = None
  _prevent_cse: bool = False
  _scan: bool = False
  _edge_chunk_size: int = 0
  _name: str | None = None

  def __post_init__(self):
    super().__post_init__(name=self._name or "leviathan")
    if self._graphs.num_levels != 1:
      raise ValueError(f"Leviathan runs on one mesh, not a hierarchy of {self._graphs.num_levels}")
    self._mesh2grid_edge_normalization_factor = self._model_config.mesh2grid_edge_normalization_factor
    self._per_variable_weights = self._model_config.per_variable_weights
    self._spatial_features_kwargs = {
      "add_node_position": False,
      "add_node_coordinates": True,
      "add_edge_fwd_azimuth": False,
      "add_edge_direction": True,
      "add_edge_length": True,
      "add_edge_receiver_coordinates": False,
    }

    # Grid/mesh nodes and {grid2mesh,mesh,mesh2grid} edges embedder.
    self._embedder_kwargs = {
      "mlp_hidden_dim": self._model_config.latent_size,
      "mlp_num_hidden_layers": self._model_config.hidden_layers,
      "output_dim": self._model_config.latent_size,
      "remat": self._remat,
      "policy": self._policy,
      "prevent_cse": self._prevent_cse,
    }

    #  Building the encoder and decoder graphs is time-consuming, as it requires a kd-tree search over the mesh or
    #  grid nodes. As there are no Haiku modules instantiated inside the constructor, a Leviathan object can be created
    #  outside a Haiku transform and then serialized. Notice that this requires serializing, among other things,
    #  TypedGraph objects. In the case of graphs, current options are:
    #    1. Extend the TypedGraph class with methods to serialize and deserialize its objects.
    #    2. Register TypedGraph as a pytree and use Orbax.
    #    3. Convert TypedGraph to an object that can be serialized with `mobydick.training.saved_model`
    #    4. Use pickle or cloudpickle.
    #  Another use of creating and saving the graphs is for fingerprinting the model (in case of multiple
    #  experiments with different graphs).
    #  When serializing graphs (or the whole model) to avoid repetitive time-consuming tasks, and not
    #  for reproducibility, pickling should be enough.

    # Encoder, which moves data from the grid to the mesh with a single message
    # passing step. `_run_grid2mesh_gnn` takes care of embedding grid and mesh nodes, and grid2mesh edges as well.
    self._grid2mesh_gnn_kwargs = {
      "embed_nodes": False,
      "embed_edges": False,
      "edge_latent_size": {"grid2mesh": self._model_config.latent_size},
      "node_latent_size": {"mesh_nodes": self._model_config.latent_size, "grid_nodes": self._model_config.latent_size},
      "mlp_hidden_size": self._model_config.latent_size,
      "mlp_num_hidden_layers": self._model_config.hidden_layers,
      "num_message_passing_steps": 1,
      "use_layer_norm": True,
      "use_concat_trick": True,
      "include_sent_messages_in_node_update": False,
      "activation": "swish",
      "f32_aggregation": True,
      "aggregate_normalization": None,
      "remat": self._remat,
      "policy": self._policy,
      "prevent_cse": self._prevent_cse,
      "scan": False,
      "edge_chunk_size": self._edge_chunk_size,
      "name": "grid2mesh_gnn",
    }

    # Processor, which performs message passing on the multi-mesh.
    # Mesh node latent representations have been computed by previous layers (encoder).
    # Processor edges are embedded using the same network as for the grid2mesh.
    self._mesh_gnn_kwargs = {
      "embed_nodes": False,
      "embed_edges": False,
      "node_latent_size": {"mesh_nodes": self._model_config.latent_size},
      "edge_latent_size": {"mesh": self._model_config.latent_size},
      "mlp_hidden_size": self._model_config.latent_size,
      "mlp_num_hidden_layers": self._model_config.hidden_layers,
      "num_message_passing_steps": self._model_config.gnn_msg_steps,
      "use_layer_norm": True,
      "use_concat_trick": True,
      "include_sent_messages_in_node_update": False,
      "activation": "swish",
      "f32_aggregation": False,
      "remat": self._remat,
      "policy": self._policy,
      "prevent_cse": self._prevent_cse,
      "scan": self._scan,
      "edge_chunk_size": self._edge_chunk_size,
      "name": "mesh_gnn",
    }

    num_surface_vars = len(set(self._task_config.target_variables) & set(ALL_SURFACE_VARS))
    assert num_surface_vars == len(set(self._task_config.target_variables) - set(ALL_VOLUME_VARS))
    num_volume_vars = len(set(self._task_config.target_variables) & set(ALL_VOLUME_VARS))
    assert num_volume_vars == len(set(self._task_config.target_variables) - set(ALL_SURFACE_VARS))
    num_outputs = num_surface_vars + len(self._task_config.levels) * num_volume_vars

    # Decoder, which moves data from the mesh back into the grid with a single
    # message passing step.
    # Grid node latent representations have been computed by previous layers (encoder).
    # mesh2grid edges are embedded using the same network as for the grid2mesh.
    self._mesh2grid_gnn_kwargs = {
      # Require a specific node dimensionaly for the grid node outputs.
      "node_output_size": {"grid_nodes": num_outputs},
      "embed_nodes": False,
      "embed_edges": False,
      "edge_latent_size": {"mesh2grid": self._model_config.latent_size},
      "node_latent_size": {"mesh_nodes": self._model_config.latent_size, "grid_nodes": self._model_config.latent_size},
      "mlp_hidden_size": self._model_config.latent_size,
      "mlp_num_hidden_layers": self._model_config.hidden_layers,
      "num_message_passing_steps": 1,
      "use_layer_norm": True,
      "use_concat_trick": True,
      "include_sent_messages_in_node_update": False,
      "activation": "swish",
      "f32_aggregation": False,
      "remat": self._remat,
      "policy": self._policy,
      "prevent_cse": self._prevent_cse,
      "scan": False,
      "edge_chunk_size": self._edge_chunk_size,
      "name": "mesh2grid_gnn",
    }

    # Grid nodes are the unmasked grid points, row-major (indices into the flattened grid); mesh nodes the vertices of
    # the mesh. The graphs are those of the graph file, with the structural features of their nodes and edges.
    grid = self._graphs.grid
    self._grid_shape = (len(grid.lat), len(grid.lon))
    self._grid_node_indices = self._graphs.grid_points
    self._num_grid_nodes = self._grid_node_indices.shape[0]
    grid_nodes_lon, grid_nodes_lat = np.meshgrid(np.asarray(grid.lon, np.float32), np.asarray(grid.lat, np.float32))
    self._grid_nodes_lat = grid_nodes_lat.reshape([-1])[self._grid_node_indices]
    self._grid_nodes_lon = grid_nodes_lon.reshape([-1])[self._grid_node_indices]

    mesh_graph = self._graphs.meshes[0].mesh_graph
    self._num_mesh_nodes = mesh_graph.vertices.shape[0]
    mesh_nodes_lat, mesh_nodes_lon = cartesian_to_lat_lon(mesh_graph.vertices)
    # Convert to f32 to ensure the lat/lon features aren't in f64.
    self._mesh_nodes_lat = mesh_nodes_lat.astype(np.float32)
    self._mesh_nodes_lon = mesh_nodes_lon.astype(np.float32)

    encoder, decoder = self._graphs.encoders[0], self._graphs.decoders[0]
    self._grid2mesh_graph_structure = self._typed_graph(
      "grid2mesh", "grid_nodes", "mesh_nodes", encoder.senders, encoder.receivers
    )
    self._mesh_graph_structure = self._typed_graph("mesh", "mesh_nodes", "mesh_nodes", *mesh_graph.edges)
    self._mesh2grid_graph_structure = self._typed_graph(
      "mesh2grid",
      "mesh_nodes",
      "grid_nodes",
      decoder.senders,
      decoder.receivers,
      edge_normalization=self._mesh2grid_edge_normalization_factor,
    )

  def _typed_graph(
    self,
    edge_set: str,
    sender_nodes: str,
    receiver_nodes: str,
    senders: np.ndarray,
    receivers: np.ndarray,
    edge_normalization: float | None = None,
  ) -> typed_graph.TypedGraph:
    """The graph of one edge set, from grid to mesh nodes, among mesh nodes or from mesh to grid nodes, with the
    structural features of its nodes and edges (those that depend on the nodes' latitudes and longitudes)."""
    positions = {
      "grid_nodes": (self._grid_nodes_lat, self._grid_nodes_lon),
      "mesh_nodes": (self._mesh_nodes_lat, self._mesh_nodes_lon),
    }
    if sender_nodes == receiver_nodes:
      node_lat, node_lon = positions[sender_nodes]
      node_features, edge_features = model_utils.get_graph_spatial_features(
        node_lat=node_lat, node_lon=node_lon, senders=senders, receivers=receivers, **self._spatial_features_kwargs
      )
      features = {sender_nodes: node_features}
    else:
      (senders_lat, senders_lon), (receivers_lat, receivers_lon) = positions[sender_nodes], positions[receiver_nodes]
      senders_features, receivers_features, edge_features = model_utils.get_bipartite_graph_spatial_features(
        senders_node_lat=senders_lat,
        senders_node_lon=senders_lon,
        receivers_node_lat=receivers_lat,
        receivers_node_lon=receivers_lon,
        senders=senders,
        receivers=receivers,
        edge_normalization=edge_normalization,
        **self._spatial_features_kwargs,
      )
      features = {sender_nodes: senders_features, receiver_nodes: receivers_features}
    sizes = {"grid_nodes": self._num_grid_nodes, "mesh_nodes": self._num_mesh_nodes}
    assert all(node_features.shape[0] == sizes[name] for name, node_features in features.items())
    assert len(senders) == len(receivers) == edge_features.shape[0]
    nodes = {
      name: typed_graph.NodeSet(n_node=np.array([sizes[name]]), features=features[name])
      for name in ("grid_nodes", "mesh_nodes")
      if name in features
    }
    logger.info(f"{edge_set} graph: {', '.join(f'{sizes[name]} {name}' for name in nodes)} and {len(senders)} edges.")
    edges = typed_graph.EdgeSet(
      n_edge=np.array([len(senders)]),
      indices=typed_graph.EdgesIndices(senders=senders, receivers=receivers),
      features=edge_features,
    )
    return typed_graph.TypedGraph(
      context=typed_graph.Context(n_graph=np.array([1]), features=()),
      nodes=nodes,
      edges={typed_graph.EdgeSetKey(edge_set, (sender_nodes, receiver_nodes)): edges},
    )

  def __call__(  # ty: ignore[invalid-method-override]  # optional keyword arguments of the base class
    self,
    inputs: xarray.Dataset,
    targets_template: xarray.Dataset,
    forcings: xarray.Dataset,
    is_training: bool = False,
  ) -> xarray.Dataset:
    _check_rollout_inputs(inputs, self._task_config)
    # Convert all input data into flat vectors for each of the grid nodes.
    # xarray (batch, time, lat, lon, level, multiple vars, forcings)
    # -> [num_grid_nodes, batch, num_channels]
    grid_node_features = self._inputs_to_grid_node_features(inputs, forcings)

    # Transfer data for the grid to the mesh,
    # [num_mesh_nodes, batch, latent_size], [num_grid_nodes, batch, latent_size]
    latent_mesh_nodes, latent_grid_nodes = self._run_grid2mesh_gnn(grid_node_features)

    # Run message passing in the (multi-)mesh.
    # [num_mesh_nodes, batch, latent_size]
    updated_latent_mesh_nodes = self._run_mesh_gnn(latent_mesh_nodes)

    # Transfer data from the mesh to the grid.
    # [num_grid_nodes, batch, output_size]
    output_grid_nodes = self._run_mesh2grid_gnn(updated_latent_mesh_nodes, latent_grid_nodes)

    # Convert output flat vectors for the grid nodes to the format of the output.
    # [num_grid_nodes, batch, output_size] ->
    # xarray (batch, one time step, lat, lon, level, multiple vars)
    return self._grid_node_outputs_to_prediction(output_grid_nodes, targets_template)

  def loss_and_predictions(  # pytype: disable=signature-mismatch  # jax-ndarray
    self,
    inputs: xarray.Dataset,
    targets: xarray.Dataset,
    forcings: xarray.Dataset,
    **kwargs,
  ) -> tuple[predictor_base.LossAndDiagnostics, xarray.Dataset]:
    # Forward pass.
    predictions = self(inputs, targets_template=targets, forcings=forcings, is_training=True)
    # Compute loss.
    loss = losses.weighted_mse(
      predictions,
      targets,
      per_variable_weights=self._per_variable_weights,
      levels_normalization_coord=self._model_config.level_weights_coord,
      weights_decreasing_with_level=self._model_config.level_weights_decreasing,
      **kwargs,
    )
    return loss, predictions  # pytype: disable=bad-return-type  # jax-ndarray

  def loss(  # pytype: disable=signature-mismatch  # jax-ndarray
    self,
    inputs: xarray.Dataset,
    targets: xarray.Dataset,
    forcings: xarray.Dataset,
    **kwargs,
  ) -> predictor_base.LossAndDiagnostics:
    loss, _ = self.loss_and_predictions(inputs, targets, forcings, **kwargs)
    return loss  # pytype: disable=bad-return-type  # jax-ndarray

  def _run_grid2mesh_gnn(
    self,
    grid_node_input_features: chex.Array,
  ) -> tuple[chex.Array, chex.Array]:
    """Runs the grid2mesh_gnn, extracting latent mesh and grid nodes."""
    # Concatenate node structural features with input features.
    batch_size = grid_node_input_features.shape[1]

    grid2mesh_graph = self._grid2mesh_graph_structure
    assert grid2mesh_graph is not None
    grid_nodes = grid2mesh_graph.nodes["grid_nodes"]
    mesh_nodes = grid2mesh_graph.nodes["mesh_nodes"]
    grid2mesh_edges_key = grid2mesh_graph.edge_key_by_name("grid2mesh")
    edges = grid2mesh_graph.edges[grid2mesh_edges_key]

    grid_node_positions = model_utils.fixed_position_features(
      grid_nodes.features.astype(grid_node_input_features.dtype)
    )
    grid_node_inputs = jnp.concatenate(
      [grid_node_input_features, _add_batch_second_axis(grid_node_positions, batch_size)],
      axis=-1,
    )
    grid_node_embedder = Embedder(**self._embedder_kwargs, name="grid_node_embedder")
    grid_node_features = grid_node_embedder(grid_node_inputs)
    new_grid_nodes = grid_nodes._replace(features=grid_node_features)

    mesh_node_positions = model_utils.fixed_position_features(
      mesh_nodes.features.astype(grid_node_input_features.dtype)
    )
    # Mesh nodes have only their positions as inputs. Upstream GraphCast padded them with zeros for the grid node
    # input channels "to make sure capacity of the embedder is identical"; the mesh node embedder has its own
    # parameters, so the zeros only made its first layer's initial weights smaller (fan-in C + 4 instead of 4) and cost
    # a matrix product: without them, validation losses and step times were the same within noise (Nov 2026).
    mesh_node_embedder = Embedder(**self._embedder_kwargs, name="mesh_node_embedder")
    mesh_node_features = mesh_node_embedder(mesh_node_positions)
    mesh_node_features = _add_batch_second_axis(mesh_node_features, batch_size)
    new_mesh_nodes = mesh_nodes._replace(features=mesh_node_features)

    # Broadcast edge structural features to the required batch size.
    edge_embedder = Embedder(**self._embedder_kwargs, name="grid2mesh_edge_embedder")
    edge_features = edge_embedder(edges.features.astype(grid_node_input_features.dtype))
    edge_features = _add_batch_second_axis(edge_features, batch_size)
    new_edges = edges._replace(features=edge_features)

    input_graph = self._grid2mesh_graph_structure._replace(
      edges={grid2mesh_edges_key: new_edges},
      nodes={"grid_nodes": new_grid_nodes, "mesh_nodes": new_mesh_nodes},
    )

    # Create and run the GNN.
    grid2mesh_gnn = deep_typed_graph_net.DeepTypedGraphNet(**self._grid2mesh_gnn_kwargs)
    grid2mesh_out = grid2mesh_gnn(input_graph)
    latent_mesh_nodes = grid2mesh_out.nodes["mesh_nodes"].features
    latent_grid_nodes = grid2mesh_out.nodes["grid_nodes"].features
    assert latent_grid_nodes.shape[0] == self._num_grid_nodes and latent_mesh_nodes.shape[0] == self._num_mesh_nodes
    return latent_mesh_nodes, latent_grid_nodes

  def _run_mesh_gnn(
    self,
    latent_mesh_nodes: chex.Array,
  ) -> chex.Array:
    """Runs the mesh_gnn, extracting updated latent mesh nodes."""

    # Add the structural edge features of this graph. Note we don't need
    # to add the structural node features, because these are already part of
    # the latent state, via the original Grid2Mesh gnn, however, we need
    # the edge ones, because it is the first time we are seeing this particular
    # set of edges.
    batch_size = latent_mesh_nodes.shape[1]

    mesh_graph = self._mesh_graph_structure
    assert mesh_graph is not None
    mesh_edges_key = mesh_graph.edge_key_by_name("mesh")
    edges = mesh_graph.edges[mesh_edges_key]

    # We are assuming here that the mesh gnn uses a single set of edge keys
    # named "mesh" for the edges and that it uses a single set of nodes named
    # "mesh_nodes"
    msg = "The setup currently requires to only have one kind of edge in the mesh GNN."
    assert len(mesh_graph.edges) == 1, msg

    edge_embedder = Embedder(**self._embedder_kwargs, name="mesh_edge_embedder")
    edge_features = edge_embedder(edges.features.astype(latent_mesh_nodes.dtype))
    edge_features = _add_batch_second_axis(edge_features, batch_size)
    new_edges = edges._replace(features=edge_features)

    nodes = mesh_graph.nodes["mesh_nodes"]
    nodes = nodes._replace(features=latent_mesh_nodes)

    input_graph = mesh_graph._replace(edges={mesh_edges_key: new_edges}, nodes={"mesh_nodes": nodes})
    # Create and run the GNN.
    mesh_gnn = deep_typed_graph_net.DeepTypedGraphNet(**self._mesh_gnn_kwargs)
    mesh_out = mesh_gnn(input_graph)
    updated_latent_mesh_nodes = mesh_out.nodes["mesh_nodes"].features
    assert updated_latent_mesh_nodes.shape[0] == self._num_mesh_nodes
    return updated_latent_mesh_nodes

  def _run_mesh2grid_gnn(
    self,
    updated_latent_mesh_nodes: chex.Array,
    latent_grid_nodes: chex.Array,
  ) -> chex.Array:
    """Runs the mesh2grid_gnn, extracting the output grid nodes."""

    # Add the structural edge features of this graph. Note we don't need
    # to add the structural node features, because these are already part of
    # the latent state, via the original Grid2Mesh gnn, however, we need
    # the edge ones, because it is the first time we are seeing this particular
    # set of edges.
    batch_size = updated_latent_mesh_nodes.shape[1]

    mesh2grid_graph = self._mesh2grid_graph_structure
    assert mesh2grid_graph is not None
    mesh_nodes = mesh2grid_graph.nodes["mesh_nodes"]
    grid_nodes = mesh2grid_graph.nodes["grid_nodes"]
    mesh2grid_key = mesh2grid_graph.edge_key_by_name("mesh2grid")
    edges = mesh2grid_graph.edges[mesh2grid_key]

    new_mesh_nodes = mesh_nodes._replace(features=updated_latent_mesh_nodes)
    new_grid_nodes = grid_nodes._replace(features=latent_grid_nodes)

    edge_embedder = Embedder(**self._embedder_kwargs, name="mesh2grid_edge_embedder")
    edge_features = edge_embedder(edges.features.astype(latent_grid_nodes.dtype))
    edge_features = _add_batch_second_axis(edge_features, batch_size)
    new_edges = edges._replace(features=edge_features)

    input_graph = mesh2grid_graph._replace(
      edges={mesh2grid_key: new_edges},
      nodes={"mesh_nodes": new_mesh_nodes, "grid_nodes": new_grid_nodes},
    )
    # Create and run the GNN.
    mesh2grid_gnn = deep_typed_graph_net.DeepTypedGraphNet(**self._mesh2grid_gnn_kwargs)
    mesh2grid_out = mesh2grid_gnn(input_graph)
    output_grid_nodes = mesh2grid_out.nodes["grid_nodes"].features
    assert output_grid_nodes.shape[0] == self._num_grid_nodes
    return output_grid_nodes

  def _inputs_to_grid_node_features(
    self,
    inputs: xarray.Dataset,
    forcings: xarray.Dataset,
  ) -> chex.Array:
    """xarrays -> [num_grid_nodes, batch, num_channels]."""

    # xarray `Dataset` (batch, time, lat, lon, level, multiple vars)
    # to xarray `DataArray` (batch, lat, lon, channels)
    stacked_inputs = model_utils.dataset_to_stacked(inputs)
    # Forcings off the grid (e.g. only year progress) are broadcast to the grid of the inputs.
    stacked_forcings = model_utils.dataset_to_stacked(forcings, sizes={**inputs.sizes, **forcings.sizes})
    stacked_inputs = xarray.concat([stacked_inputs, stacked_forcings], dim="channels")

    # xarray `DataArray` (batch, lat, lon, channels)
    # to single numpy array with shape [lat_lon_node, batch, channels]
    grid_xarray_lat_lon_leading = model_utils.lat_lon_to_leading_axes(stacked_inputs)
    grid_node_features = xarray_jax.unwrap(grid_xarray_lat_lon_leading.data).reshape(
      (-1,) + grid_xarray_lat_lon_leading.data.shape[2:]
    )
    return grid_node_features[self._grid_node_indices]

  def _grid_node_outputs_to_prediction(
    self,
    grid_node_outputs: chex.Array,
    targets_template: xarray.Dataset,
  ) -> xarray.Dataset:
    """[num_grid_nodes, batch, num_outputs] -> xarray."""

    # numpy array with shape [lat_lon_node, batch, channels]
    # to xarray `DataArray` (batch, lat, lon, channels)
    grid_shape = self._grid_shape
    grid_node_outputs = grid_node_outputs[: self._num_grid_nodes, ...]  # ty: ignore[invalid-argument-type]
    # Back to all grid points: masked points predict zero.
    grid_node_outputs = (
      jnp.zeros((grid_shape[0] * grid_shape[1],) + grid_node_outputs.shape[1:], grid_node_outputs.dtype)
      .at[self._grid_node_indices]
      .set(grid_node_outputs)
    )
    grid_outputs_lat_lon_leading = jax.lax.reshape(grid_node_outputs, grid_shape + grid_node_outputs.shape[1:])
    dims = ("lat", "lon", "batch", "channels")
    grid_xarray_lat_lon_leading = xarray_jax.DataArray(data=grid_outputs_lat_lon_leading, dims=dims)
    grid_xarray = model_utils.restore_leading_axes(grid_xarray_lat_lon_leading)

    # xarray `DataArray` (batch, lat, lon, channels)
    # to xarray `Dataset` (batch, one time step, lat, lon, level, multiple vars)
    return model_utils.stacked_to_dataset(grid_xarray.variable, targets_template)


def _add_batch_second_axis(data, batch_size):
  # data [leading_dim, trailing_dim]
  assert data.ndim == 2
  ones = jnp.ones([batch_size, 1], dtype=data.dtype)
  return data[:, None] * ones  # [leading_dim, batch, trailing_dim]


def _check_rollout_inputs(inputs: xarray.Dataset, task: TaskConfig) -> None:
  """An autoregressive rollout feeds predictions back as inputs: every input must be predicted (a target), given (a
  forcing), or constant (no time dimension, e.g. bathymetry or masks), which the rollout reuses at every step
  (autoregressive.Predictor._get_and_validate_constant_inputs)."""
  rolled = set(task.target_variables) | set(task.forcing_variables)
  if varying := sorted(name for name in task.input_variables if name not in rolled and "time" in inputs[name].dims):
    raise ValueError(
      f"Input variables {varying} are neither predicted, forced nor constant: they cannot be rolled out."
    )
