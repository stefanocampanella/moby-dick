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

import contextlib
import dataclasses
import itertools
import logging
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import chex
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import xarray

from mobydick.geometry.gis import (
  cartesian_to_lat_lon,
)
from mobydick.gnn import deep_typed_graph_net, edge_sums, typed_graph
from mobydick.gnn.layer_norm import Kernel
from mobydick.graphs.model_graphs import ModelGraphs
from mobydick.graphs.partition import SPACE_AXIS, Part
from mobydick.leviathan import features as model_utils
from mobydick.leviathan.config import LeviathanConfig
from mobydick.leviathan.features import Embedder
from mobydick.leviathan.prolongation import Rows, correct, decoder_rows
from mobydick.predictors import base, losses
from mobydick.task import Task
from mobydick.xarray_utils import xarray_jax

logger = logging.getLogger(__name__)


# # TODO: add parameters documentation
@dataclasses.dataclass(repr=True)
class Leviathan(hk.Module, base.Predictor):
  """Leviathan predictor: an encoder-processor-decoder graph neural network derived from GraphCast.

  The model works on the graphs of a graph store (`mobydick.graphs.graph_store`), with one mesh or a hierarchy:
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
    only. In a hierarchy each mesh has its own, before and after the coarser
    meshes: a multigrid V-cycle (`_run_v_cycle`).
  * Mesh2Grid graph: Graph that contains all nodes. This graph is strictly
    bipartite with edges going from mesh nodes to grid nodes such that each grid
    nodes is connected to the 3 vertices of the closest mesh triangle. The mesh2grid_gnn will operate in this graph. It will
    process the updated latent state of the mesh nodes, and the latent state
    of the grid nodes, to produce the final output for the grid nodes. With the
    interpolating decoder (`LeviathanConfig.decoder`) the change of the mesh nodes
    is interpolated on it instead (`leviathan.prolongation`).

  The model is built on top of `TypedGraph`s so the different types of nodes and
  edges can be stored and treated separately.

  """

  _settings: LeviathanConfig
  _task: Task
  _graphs: ModelGraphs
  _remat: bool = False
  _policy: Callable[..., bool] | None = None
  _prevent_cse: bool = False
  _scan: bool = False
  _compress_step_inputs: bool = False
  _edge_chunk_size: int = 0
  _layer_norm_kernel: Kernel = "xla"
  # The parts of the graphs (`mobydick.graphs.partition`) that the backward pass runs on, one after the other. Empty: on the
  # whole graphs at once.
  _gradient_parts: Sequence[Part] = ()
  # The parts that the devices along `SPACE_AXIS` run, one each: forward and backward pass. The model is then used inside
  # `shard_map`, except to make its parameters. Empty: every device runs the whole graphs.
  _device_parts: Sequence[Part] = ()
  _name: str | None = None

  def __post_init__(self):
    super().__post_init__(name=self._name or "leviathan")
    if len(self._settings.cycle_steps) != 2 * self._graphs.num_levels - 1:
      raise ValueError(
        f"The graph store has {self._graphs.num_levels} meshes: gnn_msg_steps needs {2 * self._graphs.num_levels - 1} "
        f"numbers, the steps down and up the V-cycle, not {self._settings.gnn_msg_steps}"
      )
    self._mesh2grid_edge_normalization_factor = self._settings.mesh2grid_edge_normalization_factor
    self._per_variable_weights = self._settings.per_variable_weights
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
      "mlp_hidden_dim": self._settings.latent_size,
      "mlp_num_hidden_layers": self._settings.hidden_layers,
      "output_dim": self._settings.latent_size,
      "remat": self._remat,
      "prevent_cse": self._prevent_cse,
      "layer_norm_kernel": self._layer_norm_kernel,
    }
    self._edge_embedder_kwargs = {
      **self._embedder_kwargs,
      "output_dim": self._settings.edge_latent_size,
      "chunk_size": self._edge_chunk_size,
    }

    # Encoder, which moves data from the grid to the mesh with a single message
    # passing step. `_run_grid2mesh_gnn` takes care of embedding grid and mesh nodes, and grid2mesh edges as well.
    self._grid2mesh_gnn_kwargs = {
      "embed_nodes": False,
      "embed_edges": False,
      "edge_latent_size": {"grid2mesh": self._settings.edge_latent_size},
      "node_latent_size": {"mesh_nodes": self._settings.latent_size, "grid_nodes": self._settings.latent_size},
      "mlp_hidden_size": self._settings.latent_size,
      "mlp_num_hidden_layers": self._settings.hidden_layers,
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
      "compress_step_inputs": self._compress_step_inputs,
      "edge_chunk_size": self._edge_chunk_size,
      "layer_norm_kernel": self._layer_norm_kernel,
      "name": "grid2mesh_gnn",
    }

    # Processors, which perform message passing on one mesh, whose node latent representations have been computed by
    # previous layers (an encoder or a prolongation).
    self._mesh_gnn_kwargs = {
      "embed_nodes": False,
      "embed_edges": False,
      "mlp_hidden_size": self._settings.latent_size,
      "mlp_num_hidden_layers": self._settings.hidden_layers,
      "use_layer_norm": True,
      "use_concat_trick": True,
      "include_sent_messages_in_node_update": False,
      "activation": "swish",
      "f32_aggregation": True,
      "remat": self._remat,
      "policy": self._policy,
      "prevent_cse": self._prevent_cse,
      "scan": self._scan,
      "compress_step_inputs": self._compress_step_inputs,
      "edge_chunk_size": self._edge_chunk_size,
      "layer_norm_kernel": self._layer_norm_kernel,
    }

    # Decoder, which moves data from the mesh back into the grid with a single
    # message passing step.
    # Grid node latent representations have been computed by previous layers (encoder).
    # mesh2grid edges are embedded using the same network as for the grid2mesh.
    self._mesh2grid_gnn_kwargs = {
      "embed_nodes": False,
      "embed_edges": False,
      "edge_latent_size": {"mesh2grid": self._settings.edge_latent_size},
      "node_latent_size": {"mesh_nodes": self._settings.latent_size, "grid_nodes": self._settings.latent_size},
      "mlp_hidden_size": self._settings.latent_size,
      "mlp_num_hidden_layers": self._settings.hidden_layers,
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
      "compress_step_inputs": self._compress_step_inputs,
      "edge_chunk_size": self._edge_chunk_size,
      "layer_norm_kernel": self._layer_norm_kernel,
      "name": "mesh2grid_gnn",
    }

    # Grid nodes are the unmasked grid points, row-major (indices into the flattened grid); mesh nodes the vertices of
    # the mesh. The graphs are those of the graph store, with the structural features of their nodes and edges.
    grid = self._graphs.grid
    self._grid_shape = (len(grid.lat), len(grid.lon))
    self._grid_node_indices = self._graphs.grid_points
    self._num_grid_nodes = self._grid_node_indices.shape[0]
    grid_nodes_lon, grid_nodes_lat = np.meshgrid(np.asarray(grid.lon, np.float32), np.asarray(grid.lat, np.float32))
    self._grid_nodes_lat = grid_nodes_lat.reshape([-1])[self._grid_node_indices]
    self._grid_nodes_lon = grid_nodes_lon.reshape([-1])[self._grid_node_indices]

    # The latitudes and longitudes of each node set, in f32 to ensure that the features aren't in f64.
    self._node_positions = {"grid_nodes": (self._grid_nodes_lat, self._grid_nodes_lon)}
    for level, mesh in enumerate(self._graphs.meshes):
      lat, lon = cartesian_to_lat_lon(mesh.mesh_graph.vertices)
      self._node_positions[_mesh_name(level, "nodes")] = (lat.astype(np.float32), lon.astype(np.float32))
    self._num_mesh_nodes = len(self._graphs.meshes[0].mesh_graph.vertices)

    encoder, decoder = self._graphs.encoders[0], self._graphs.decoders[0]
    self._grid2mesh_graph_structure = self._typed_graph(
      "grid2mesh", "grid_nodes", "mesh_nodes", encoder.senders, encoder.receivers
    )
    # The processor of each mesh, and the encoders from each mesh to the next, coarser one.
    self._mesh_graph_structures = [
      self._typed_graph("mesh", _mesh_name(level, "nodes"), _mesh_name(level, "nodes"), *mesh.mesh_graph.edges)
      for level, mesh in enumerate(self._graphs.meshes)
    ]
    self._mesh_encoder_structures = [
      self._typed_graph(
        "fine2coarse", _mesh_name(level, "nodes"), _mesh_name(level + 1, "nodes"), edges.senders, edges.receivers
      )
      for level, edges in enumerate(self._graphs.encoders[1:])
    ]
    if self._settings.decoder == "gnn":
      self._mesh_decoder_structures = [
        self._typed_graph(
          "coarse2fine", _mesh_name(level + 1, "nodes"), _mesh_name(level, "nodes"), edges.senders, edges.receivers
        )
        for level, edges in enumerate(self._graphs.decoders[1:])
      ]
      self._mesh2grid_graph_structure = self._typed_graph(
        "mesh2grid",
        "mesh_nodes",
        "grid_nodes",
        decoder.senders,
        decoder.receivers,
        edge_normalization=self._mesh2grid_edge_normalization_factor,
      )
    else:
      self._decoder_rows = [decoder_rows(edges) for edges in self._graphs.decoders]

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
    positions = self._node_positions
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
    sizes = {name: len(positions[name][0]) for name in (sender_nodes, receiver_nodes)}
    assert all(node_features.shape[0] == sizes[name] for name, node_features in features.items())
    assert len(senders) == len(receivers) == edge_features.shape[0]
    nodes = {
      name: typed_graph.NodeSet(n_node=np.array([sizes[name]]), features=features[name])
      for name in sorted(features)  # The grid before the meshes.
    }
    logger.info(f"{edge_set} graph: {', '.join(f'{sizes[name]} {name}' for name in nodes)} and {len(senders)} edges.")
    edges = typed_graph.EdgeSet(
      n_edge=np.array([len(senders)]),
      indices=typed_graph.EdgesIndices(
        senders=senders,
        receivers=receivers,
        sent_table=edge_sums.make_edge_table(senders, sizes[sender_nodes]),
        received_table=edge_sums.make_edge_table(receivers, sizes[receiver_nodes]),
      ),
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
    _check_rollout_inputs(inputs, self._task)
    # Convert all input data into flat vectors for each of the grid nodes.
    # xarray (batch, time, lat, lon, level, multiple vars, forcings)
    # -> [num_grid_nodes, batch, num_channels]
    grid_node_features = self._inputs_to_grid_node_features(inputs, forcings)

    # [num_grid_nodes, batch, output_size]
    # One output per channel of the targets: a variable has one per depth level, or one without depth.
    num_outputs = sum(model_utils.stacked_channels(targets_template).values())
    if self._device_parts:
      output_grid_nodes = self._run_own_part(grid_node_features, num_outputs)
    elif self._gradient_parts and not hk.running_init():
      output_grid_nodes = self._run_with_gradient_by_parts(grid_node_features, num_outputs)
    else:
      output_grid_nodes = self._run_networks(grid_node_features, num_outputs)

    # Convert output flat vectors for the grid nodes to the format of the output.
    # [num_grid_nodes, batch, output_size] ->
    # xarray (batch, one time step, lat, lon, level, multiple vars)
    return self._grid_node_outputs_to_prediction(output_grid_nodes, targets_template)

  @hk.transparent
  def _run_networks(self, grid_node_features: chex.Array, num_outputs: int) -> chex.Array:
    """The outputs [num_grid_nodes, batch, num_outputs] from the inputs [num_grid_nodes, batch, num_channels]."""
    # Transfer data for the grid to the mesh,
    # [num_mesh_nodes, batch, latent_size], [num_grid_nodes, batch, latent_size]
    latent_mesh_nodes, latent_grid_nodes = self._run_grid2mesh_gnn(grid_node_features)

    # Run message passing in the mesh, or in the meshes of a hierarchy.
    # [num_mesh_nodes, batch, latent_size]
    updated_latent_mesh_nodes = self._run_v_cycle(0, latent_mesh_nodes)

    # Transfer data from the mesh to the grid.
    # [num_grid_nodes, batch, output_size]
    if self._settings.decoder == "interpolation":
      return self._run_interpolating_decoder(
        latent_mesh_nodes, updated_latent_mesh_nodes, latent_grid_nodes, num_outputs
      )
    return self._run_mesh2grid_gnn(updated_latent_mesh_nodes, latent_grid_nodes, num_outputs)

  @hk.transparent
  def _run_own_part(self, grid_node_features: chex.Array, num_outputs: int) -> chex.Array:
    """`_run_networks` with the devices along `SPACE_AXIS` working together: each has the inputs of all the grid nodes, runs
    the networks on its own part of the graphs, and gets the outputs of the others. X-MeshGraphNet's halo partitioning
    (https://arxiv.org/abs/2411.17164): the devices communicate here only, once for each step of the model, and not in the
    message passing steps. The gradients need nothing more: the sum over the devices is that of the parts."""
    stacked = self._stack_parts(self._device_parts)
    initializing = hk.running_init()
    # The parameters do not depend on the part. They are made outside `shard_map`, on one device, which may not hold the
    # activations of the whole graphs.
    index = 0 if initializing else jax.lax.axis_index(SPACE_AXIS)
    part = jax.tree.map(lambda x: jnp.asarray(x)[index], stacked)
    features = jnp.take(grid_node_features, part.grid_nodes, axis=0, mode="fill", fill_value=0)
    with self._on_part(part.networks):
      outputs = self._run_networks(features, num_outputs)[part.local_outputs]
    whole = jnp.zeros((len(self._grid_node_indices), *outputs.shape[1:]), outputs.dtype)
    whole = whole.at[part.outputs].set(outputs, mode="drop")
    return whole if initializing else jax.lax.psum(whole, SPACE_AXIS)

  @hk.transparent
  def _run_with_gradient_by_parts(self, grid_node_features: chex.Array, num_outputs: int) -> chex.Array:
    """`_run_networks`, whose backward pass runs the model again on one part of the graphs at a time, and adds up the
    gradients: X-MeshGraphNet's halo partitioning with gradient aggregation (https://arxiv.org/abs/2411.17164), here only
    for the gradient. What a part keeps for its backward pass (the inputs of the message passing steps) is gone before the
    next one starts. The predictions are those of the whole graphs; the gradients too, up to rounding, as every output
    belongs to one part that has all it depends on. First derivatives only, in reverse mode."""

    stacked = self._stack_parts(self._gradient_parts)

    @hk.transform
    def run_networks(features, part):
      if part is None:
        return self._run_networks(features, num_outputs)
      with self._on_part(part.networks):
        return self._run_networks(features, num_outputs)[part.local_outputs]

    def convert(features, part):
      # Traced here, where Haiku's getters that cast the parameters apply: the backward pass runs outside of them.
      run, captured = jax.closure_convert(
        lambda p, x, part: run_networks.apply(p, None, x, part), params, features, part
      )
      if captured:
        raise NotImplementedError("The networks depend on traced values other than the parameters and the inputs")
      return run

    def take(values, indices):
      return jnp.take(values, indices, axis=0, mode="fill", fill_value=0)

    prefix = self.module_name
    params = {name: p for name, p in hk.get_params().items() if name == prefix or name.startswith(f"{prefix}/")}
    first = jax.tree.map(lambda x: jnp.asarray(x[0]), stacked)
    run_whole = convert(grid_node_features, None)
    run_part = convert(take(grid_node_features, first.grid_nodes), first)

    @jax.custom_vjp
    def run(params, features):
      return run_whole(params, features, None)

    def forward(params, features):
      return run_whole(params, features, None), (params, features)

    def backward(residuals, cotangents):
      params, features = residuals

      def add_part(total, part):
        params_total, features_total = total
        _, vjp = jax.vjp(lambda p, x: run_part(p, x, part), params, take(features, part.grid_nodes))
        params_gradient, features_gradient = vjp(take(cotangents, part.outputs))
        features_total = features_total.at[part.grid_nodes].add(features_gradient, mode="drop")
        return (jax.tree.map(jnp.add, params_total, params_gradient), features_total), None

      # A loop: XLA would run separate computations side by side, and keep the activations of all the parts at once.
      # The sum starts at 0, varying over the devices of a batch as what is added to it.
      zeros = jax.tree.map(lambda x: jax.lax.stop_gradient(x) * 0, (params, features))
      return jax.lax.scan(add_part, zeros, stacked)[0]

    run.defvjp(forward, backward)
    return run(params, grid_node_features)

  def _stack_parts(self, parts: Sequence[Part]) -> "_StackedParts":
    """The graphs of the networks on each part, along a leading axis, for a loop over the parts. The sets of nodes and edges
    are padded to those of the largest part: with nodes of no edges, and edges from the last of these to itself. The
    structural features are those of the whole graphs: made from the part they would differ, as the lengths of the edges
    are divided by the largest."""
    levels = ["grid_nodes", *(_mesh_name(level, "nodes") for level in range(self._graphs.num_levels))]
    nodes = [dict(zip(levels, (part.grid_nodes, *part.mesh_nodes), strict=True)) for part in parts]
    sizes = {name: max(len(each[name]) for each in nodes) + 1 for name in levels}  # At least one to pad the edges with.

    def stack(graph, edges, level):
      return _stack_subgraphs(graph, nodes, [getattr(part, edges)[level] for part in parts], sizes)

    networks: dict[str, Any] = {
      "_grid2mesh_graph_structure": stack(self._grid2mesh_graph_structure, "encoder_edges", 0),
      "_mesh_graph_structures": [
        stack(graph, "processor_edges", level) for level, graph in enumerate(self._mesh_graph_structures)
      ],
      "_mesh_encoder_structures": [
        stack(graph, "encoder_edges", level) for level, graph in enumerate(self._mesh_encoder_structures, 1)
      ],
    }
    if self._settings.decoder == "gnn":
      networks["_mesh_decoder_structures"] = [
        stack(graph, "decoder_edges", level) for level, graph in enumerate(self._mesh_decoder_structures, 1)
      ]
      networks["_mesh2grid_graph_structure"] = stack(self._mesh2grid_graph_structure, "decoder_edges", 0)
    else:
      networks["_decoder_rows"] = [
        _stack_rows(
          self._decoder_rows[level],
          [(each[fine], each[coarse]) for each in nodes],
          [edges.receivers[part.decoder_edges[level]] for part in parts],
          sizes[fine],
        )
        for level, (edges, (fine, coarse)) in enumerate(
          zip(self._graphs.decoders, itertools.pairwise(levels), strict=True)
        )
      ]
    num_outputs = max(len(part.outputs) for part in parts)
    beyond = len(self._grid_node_indices)
    return _StackedParts(
      networks=networks,
      grid_nodes=_stack([part.grid_nodes for part in parts], sizes["grid_nodes"], beyond),
      outputs=_stack([part.outputs for part in parts], num_outputs, beyond),
      local_outputs=_stack(
        [np.searchsorted(part.grid_nodes, part.outputs) for part in parts], num_outputs, sizes["grid_nodes"] - 1
      ),
    )

  @contextlib.contextmanager
  def _on_part(self, networks: dict[str, Any]):
    """Within this context the networks run on the graphs of a part (`_stack_parts`), instead of the whole ones."""
    encoder = networks["_grid2mesh_graph_structure"]
    replaced = {
      "_num_grid_nodes": encoder.node_features["grid_nodes"].shape[0],
      "_num_mesh_nodes": encoder.node_features["mesh_nodes"].shape[0],
      **jax.tree.map(
        lambda part, whole: _with_arrays(whole, part) if isinstance(part, _PartGraph) else part,
        networks,
        {name: getattr(self, name) for name in networks},
        is_leaf=lambda x: isinstance(x, _PartGraph),
      ),
    }
    whole = {name: getattr(self, name) for name in replaced}
    try:
      for name, value in replaced.items():
        setattr(self, name, value)
      yield
    finally:
      for name, value in whole.items():
        setattr(self, name, value)

  def loss_and_predictions(  # pytype: disable=signature-mismatch  # jax-ndarray
    self,
    inputs: xarray.Dataset,
    targets: xarray.Dataset,
    forcings: xarray.Dataset,
    **kwargs,
  ) -> tuple[base.LossAndDiagnostics, xarray.Dataset]:
    # Forward pass.
    predictions = self(inputs, targets_template=targets, forcings=forcings, is_training=True)
    # Compute loss.
    loss = losses.weighted_mse(
      predictions,
      targets,
      per_variable_weights=self._per_variable_weights,
      **kwargs,
    )
    return loss, predictions  # pytype: disable=bad-return-type  # jax-ndarray

  def loss(  # pytype: disable=signature-mismatch  # jax-ndarray
    self,
    inputs: xarray.Dataset,
    targets: xarray.Dataset,
    forcings: xarray.Dataset,
    **kwargs,
  ) -> base.LossAndDiagnostics:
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

    grid_node_positions = model_utils.fixed_position_features(grid_nodes.features, grid_node_input_features.dtype)
    grid_node_inputs = jnp.concatenate(
      [grid_node_input_features, _add_batch_second_axis(grid_node_positions, batch_size)],
      axis=-1,
    )
    grid_node_embedder = Embedder(**self._embedder_kwargs, name="grid_node_embedder")
    grid_node_features = grid_node_embedder(grid_node_inputs)
    new_grid_nodes = grid_nodes._replace(features=grid_node_features)

    mesh_node_positions = model_utils.fixed_position_features(mesh_nodes.features, grid_node_input_features.dtype)
    # Mesh nodes have only their positions as inputs. Upstream GraphCast padded them with zeros for the grid node
    # input channels "to make sure capacity of the embedder is identical"; the mesh node embedder has its own
    # parameters, so the zeros only made its first layer's initial weights smaller (fan-in C + 4 instead of 4) and cost
    # a matrix product: without them, validation losses and step times were the same within noise (Nov 2026).
    mesh_node_embedder = Embedder(**self._embedder_kwargs, name="mesh_node_embedder")
    mesh_node_features = mesh_node_embedder(mesh_node_positions)
    mesh_node_features = _add_batch_second_axis(mesh_node_features, batch_size)
    new_mesh_nodes = mesh_nodes._replace(features=mesh_node_features)

    # Broadcast edge structural features to the required batch size.
    edge_embedder = Embedder(**self._edge_embedder_kwargs, name="grid2mesh_edge_embedder")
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

  @hk.name_like("_run_mesh_gnn")  # The method's name in the parameters' names, from when there was one mesh.
  def _run_v_cycle(self, level: int, latent_nodes: chex.Array) -> chex.Array:
    """The part of a multigrid V-cycle on the mesh `level` and the coarser ones, from the latent state of its nodes
    [num_nodes, batch, latent_size] to the updated one: message passing steps, then, unless it is the coarsest, the
    result of the next mesh (as `decoder` says: its change over its own part of the cycle, `leviathan.prolongation`, or a
    message passing step) and more steps, with parameters of their own, which continue from the edge states of the
    first."""
    steps = self._settings.cycle_steps
    steps_down, steps_up = steps[level], steps[-1 - level]
    graph = self._mesh_graph_structures[level]
    (edges_key,) = graph.edges
    if steps_down or steps_up:
      edges = self._embed_edges(graph, _mesh_name(level, "edge_embedder"), latent_nodes)
      graph = graph._replace(edges={edges_key: edges})
    nodes_name = _mesh_name(level, "nodes")

    def run_steps(graph, latent_nodes, num_steps, name):
      nodes = graph.nodes[nodes_name]._replace(features=latent_nodes)
      if not num_steps:
        return graph._replace(nodes={nodes_name: nodes})
      gnn = deep_typed_graph_net.DeepTypedGraphNet(
        **self._mesh_gnn_kwargs,
        node_latent_size={nodes_name: self._settings.latent_size},
        edge_latent_size={"mesh": self._settings.edge_latent_size},
        num_message_passing_steps=num_steps,
        name=name,
      )
      return gnn(graph._replace(nodes={nodes_name: nodes}))

    graph = run_steps(graph, latent_nodes, steps_down, _mesh_name(level, "gnn"))
    latent_nodes = graph.nodes[nodes_name].features
    if level + 1 < self._graphs.num_levels:
      before = self._run_mesh_encoder(level, latent_nodes)
      after = self._run_v_cycle(level + 1, before)

      if self._settings.decoder == "gnn":
        latent_nodes = self._run_mesh_decoder(level, latent_nodes, after)
      else:

        def prolongation(fine, before, after):
          name = f"mesh{level + 1}_to_mesh{level}_prolongation"
          return correct(fine, before, after, self._decoder_rows[level + 1], name=name, kernel=self._layer_norm_kernel)

        if self._remat:
          prolongation = hk.remat(prolongation, prevent_cse=self._prevent_cse)
        latent_nodes = prolongation(latent_nodes, before, after)
      graph = run_steps(graph, latent_nodes, steps_up, _mesh_name(level, "up_gnn"))
      latent_nodes = graph.nodes[nodes_name].features
    return latent_nodes

  def _run_mesh_encoder(self, level: int, latent_nodes: chex.Array) -> chex.Array:
    """The initial latent state of the nodes of the mesh `level + 1` [num_coarse_nodes, batch, latent_size]: the embedding
    of their positions, updated by one message passing step from the nodes of the finer mesh `level`, as the first mesh
    from the grid. The state of the finer nodes, which the correction is added to, is not updated."""
    fine, coarse = _mesh_name(level, "nodes"), _mesh_name(level + 1, "nodes")
    graph = self._mesh_encoder_structures[level]
    positions = model_utils.fixed_position_features(graph.nodes[coarse].features, latent_nodes.dtype)
    embedder = Embedder(**self._embedder_kwargs, name=_mesh_name(level + 1, "node_embedder"))
    states = {fine: latent_nodes, coarse: _add_batch_second_axis(embedder(positions), latent_nodes.shape[1])}
    return self._run_transfer(graph, states, coarse, f"mesh{level}_to_mesh{level + 1}")

  def _run_mesh_decoder(self, level: int, latent_nodes: chex.Array, coarse_nodes: chex.Array) -> chex.Array:
    """The latent state of the nodes of the mesh `level` after a message passing step from the vertices, on the next,
    coarser mesh, of the face closest to each: a learned upsampling. As in every other step, the nodes add the update to
    their own state, that of the way down."""
    fine, coarse = _mesh_name(level, "nodes"), _mesh_name(level + 1, "nodes")
    states = {fine: latent_nodes, coarse: coarse_nodes}
    return self._run_transfer(self._mesh_decoder_structures[level], states, fine, f"mesh{level + 1}_to_mesh{level}")

  @hk.transparent
  def _run_transfer(
    self, graph: typed_graph.TypedGraph, states: dict[str, chex.Array], receivers: str, name: str
  ) -> chex.Array:
    """One message passing step between two meshes, from their latent `states`, which updates the `receivers` only."""
    (edges_key,) = graph.edges
    graph = graph._replace(
      nodes={key: graph.nodes[key]._replace(features=state) for key, state in states.items()},
      edges={edges_key: self._embed_edges(graph, f"{name}_edge_embedder", states[receivers])},
    )
    gnn = deep_typed_graph_net.DeepTypedGraphNet(
      **{
        **self._grid2mesh_gnn_kwargs,
        "node_latent_size": {receivers: self._settings.latent_size},
        "edge_latent_size": {edges_key.name: self._settings.edge_latent_size},
        "name": f"{name}_gnn",
      }
    )
    return gnn(graph).nodes[receivers].features

  @hk.transparent
  def _embed_edges(self, graph: typed_graph.TypedGraph, name: str, like: chex.Array) -> typed_graph.EdgeSet:
    """The edges of a graph with one edge set, their structural features embedded (by the Haiku module `name`), of the
    type and batch size of the latent states `like`."""
    (edges,) = graph.edges.values()
    embedder = Embedder(**self._edge_embedder_kwargs, name=name)
    features = embedder(edges.features.astype(like.dtype))
    return edges._replace(features=_add_batch_second_axis(features, like.shape[1]))

  def _run_mesh2grid_gnn(
    self,
    updated_latent_mesh_nodes: chex.Array,
    latent_grid_nodes: chex.Array,
    num_outputs: int,
  ) -> chex.Array:
    """Runs the mesh2grid_gnn, extracting num_outputs features at each output grid node."""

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

    edge_embedder = Embedder(**self._edge_embedder_kwargs, name="mesh2grid_edge_embedder")
    edge_features = edge_embedder(edges.features.astype(latent_grid_nodes.dtype))
    edge_features = _add_batch_second_axis(edge_features, batch_size)
    new_edges = edges._replace(features=edge_features)

    input_graph = mesh2grid_graph._replace(
      edges={mesh2grid_key: new_edges},
      nodes={"mesh_nodes": new_mesh_nodes, "grid_nodes": new_grid_nodes},
    )
    # Create and run the GNN.
    mesh2grid_gnn = deep_typed_graph_net.DeepTypedGraphNet(
      **self._mesh2grid_gnn_kwargs, node_output_size={"grid_nodes": num_outputs}
    )
    mesh2grid_out = mesh2grid_gnn(input_graph)
    output_grid_nodes = mesh2grid_out.nodes["grid_nodes"].features
    assert output_grid_nodes.shape[0] == self._num_grid_nodes
    return output_grid_nodes

  def _run_interpolating_decoder(
    self,
    latent_mesh_nodes: chex.Array,
    updated_latent_mesh_nodes: chex.Array,
    latent_grid_nodes: chex.Array,
    num_outputs: int,
  ) -> chex.Array:
    """Adds the change of the mesh nodes' latent state over the message passing steps, interpolated, to the state of the
    grid nodes, and extracts num_outputs features at each. Grid nodes too far from the mesh to be decoded keep their
    state."""
    settings = self._settings

    def decode(before, after, latent_grid_nodes):
      latent_grid_nodes = correct(
        latent_grid_nodes,
        before,
        after,
        self._decoder_rows[0],
        name="mesh2grid_prolongation",
        kernel=self._layer_norm_kernel,
      )
      normalize = deep_typed_graph_net.input_layer_norm("grid_node_output", self._layer_norm_kernel)
      latent_grid_nodes = normalize(latent_grid_nodes)
      sizes = [settings.latent_size] * settings.hidden_layers + [num_outputs]
      return hk.nets.MLP(sizes, activation=jax.nn.swish, name="grid_node_output")(latent_grid_nodes)

    if self._remat:
      decode = hk.remat(decode, prevent_cse=self._prevent_cse)
    return decode(latent_mesh_nodes, updated_latent_mesh_nodes, latent_grid_nodes)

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


class _StackedParts(NamedTuple):
  """The parts of a gradient by parts, padded to the same sizes, along a leading axis."""

  networks: dict[str, Any]  # By the attribute of `Leviathan` that they replace.
  grid_nodes: np.ndarray  # [num_parts, num_grid_nodes], those of padding beyond the last one.
  outputs: np.ndarray  # [num_parts, num_outputs], as above: the grid nodes that belong to the part.
  local_outputs: np.ndarray  # The same as indices into `grid_nodes`.


def _stack(arrays: Sequence[np.ndarray], size: int, value: float) -> np.ndarray:
  """The arrays along a new leading axis, padded to `size` rows of `value`."""
  result = np.full((len(arrays), size, *arrays[0].shape[1:]), value, arrays[0].dtype)
  for row, array in zip(result, arrays, strict=True):
    row[: len(array)] = array
  return result


class _PartGraph(NamedTuple):
  """The arrays of a `typed_graph.TypedGraph` of one edge set, all leaves: in a `TypedGraph` the edges are static."""

  node_features: dict[str, jax.Array | np.ndarray]
  edge_features: jax.Array | np.ndarray
  indices: typed_graph.EdgesIndices


def _with_arrays(graph: typed_graph.TypedGraph, arrays: _PartGraph) -> typed_graph.TypedGraph:
  """The graph with other nodes and edges."""
  (key,) = graph.edges
  return graph._replace(
    nodes={
      name: typed_graph.NodeSet(n_node=np.array([features.shape[0]]), features=features)
      for name, features in arrays.node_features.items()
    },
    edges={
      key: typed_graph.EdgeSet(
        n_edge=np.array([arrays.edge_features.shape[0]]), indices=arrays.indices, features=arrays.edge_features
      )
    },
  )


def _stack_subgraphs(
  graph: typed_graph.TypedGraph, nodes: list[dict[str, np.ndarray]], edges: list[np.ndarray], sizes: dict[str, int]
) -> _PartGraph:
  """The graph, of one edge set, with only the nodes and the edges of each part, which must have both ends among them."""
  ((key, whole),) = graph.edges.items()
  num_edges = [len(indices) for indices in edges]
  ends, tables = [], []
  for name, indices in zip(key.node_sets, (whole.indices.senders, whole.indices.receivers), strict=True):
    local = [np.searchsorted(each[name], indices[kept]) for each, kept in zip(nodes, edges, strict=True)]
    ends.append(_stack(local, max(num_edges), sizes[name] - 1))
    tables.append(
      edge_sums.stack_edge_tables([edge_sums.make_edge_table(each, sizes[name]) for each in local], num_edges)
    )
  return _PartGraph(
    node_features={
      name: _stack([node_set.features[each[name]] for each in nodes], sizes[name], 0)
      for name, node_set in graph.nodes.items()
    },
    edge_features=_stack([whole.features[kept] for kept in edges], max(num_edges), 0),
    indices=typed_graph.EdgesIndices(*ends, *tables),
  )


def _stack_rows(
  whole: Rows, nodes: list[tuple[np.ndarray, np.ndarray]], decoded: list[np.ndarray], num_receivers: int
) -> Rows:
  """The rows of an interpolating decoder of the nodes `decoded` in each part, between its `nodes` (receivers, senders)."""
  parts = []
  for (receivers, senders), nodes_with_rows in zip(nodes, decoded, strict=True):
    kept = np.isin(whole.receivers, nodes_with_rows)
    local = np.searchsorted(receivers, whole.receivers[kept]), np.searchsorted(senders, whole.senders[kept])
    parts.append(Rows(*local, whole.weights[kept]))
  size = max(len(rows.receivers) for rows in parts)
  beyond = num_receivers + np.arange(size)  # Of padding: each another, as receivers are to be unique.
  return Rows(
    receivers=np.stack([np.concatenate([rows.receivers, beyond[len(rows.receivers) :]]) for rows in parts]),
    senders=_stack([np.asarray(rows.senders) for rows in parts], size, 0),
    weights=_stack([np.asarray(rows.weights) for rows in parts], size, 0),
  )


def _mesh_name(level: int, name: str) -> str:
  """The name of a node set or a network of the mesh `level`: mesh_<name> for the finest, the only one without a
  hierarchy, then mesh1_<name>, mesh2_<name>, ..."""
  return f"mesh_{name}" if level == 0 else f"mesh{level}_{name}"


def _add_batch_second_axis(data, batch_size):
  # data [leading_dim, trailing_dim]
  assert data.ndim == 2
  ones = jnp.ones([batch_size, 1], dtype=data.dtype)
  return data[:, None] * ones  # [leading_dim, batch, trailing_dim]


def _check_rollout_inputs(inputs: xarray.Dataset, task: Task) -> None:
  """An autoregressive rollout feeds predictions back as inputs: every input must be predicted (a target), given (a
  forcing), or constant (no time dimension, e.g. bathymetry or masks), which the rollout reuses at every step
  (autoregressive.Predictor._get_and_validate_constant_inputs)."""
  rolled = set(task.target_variables) | set(task.forcing_variables)
  if varying := sorted(name for name in task.input_variables if name not in rolled and "time" in inputs[name].dims):
    raise ValueError(
      f"Input variables {varying} are neither predicted, forced nor constant: they cannot be rolled out."
    )
