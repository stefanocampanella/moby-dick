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
"""Tests of the Leviathan model (model.py): the checks of its inputs and graphs, scan, initialization."""

import dataclasses
import re

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from jax.extend.core import subjaxprs

from mobydick.gnn import edge_sums
from mobydick.graphs import icosahedral, model_graphs
from mobydick.graphs.mesh import faces_to_edges, nearby_node_order, reorder_nodes
from mobydick.leviathan.config import LeviathanConfig
from mobydick.leviathan.model import Leviathan, _check_rollout_inputs
from mobydick.predictors.casting import Bfloat16Cast
from mobydick.task import Task
from mobydick.training.config import PolicyConfig
from mobydick.training.predictor import get_policy
from mobydick.xarray_utils import xarray_jax


def _task(input_variables: tuple[str, ...]) -> Task:
  return Task(
    input_variables=input_variables,
    target_variables=("thetao",),
    forcing_variables=("2t",),
    levels=(0,),
    input_duration="1D",
  )


def _inputs() -> xr.Dataset:
  return xr.Dataset(
    {
      "thetao": (("batch", "time", "lat", "lon"), np.zeros((1, 1, 2, 3))),
      "2t": (("batch", "time", "lat", "lon"), np.zeros((1, 1, 2, 3))),
      "deptho": (("batch", "lat", "lon"), np.zeros((1, 2, 3))),
      "swh": (("batch", "time", "lat", "lon"), np.zeros((1, 1, 2, 3))),
    }
  )


def test_predicted_forced_and_constant_inputs_can_be_rolled_out():
  """Targets, forcings and inputs without a time dimension (static fields) pass."""
  _check_rollout_inputs(_inputs(), _task(("thetao", "2t", "deptho")))


def test_time_dependent_inputs_that_are_not_rolled_out_fail():
  """A time-dependent input that is neither a target nor a forcing would be missing at the next rollout step."""
  with pytest.raises(ValueError, match="swh"):
    _check_rollout_inputs(_inputs(), _task(("thetao", "deptho", "swh")))


def test_the_model_runs_on_the_graphs_it_is_given(tiny_model):
  """The encoder, processor and GNN decoder of the model are the edges of its graphs (those of the graph store), in their
  order: the model builds no connectivity of its own."""
  tiny_model = dataclasses.replace(tiny_model, settings=tiny_model.settings.model_copy(update={"decoder": "gnn"}))
  graphs = tiny_model.graphs(tiny_model.mask.values)
  built = {}

  def build():
    model = tiny_model.leviathan(mask=tiny_model.mask.values)
    structures = {
      "grid2mesh": model._grid2mesh_graph_structure,
      "mesh": model._mesh_graph_structures[0],
      "mesh2grid": model._mesh2grid_graph_structure,
    }
    for name, graph in structures.items():
      (edges,) = graph.edges.values()
      built[name] = (edges.indices.senders, edges.indices.receivers)

  hk.transform(build).init(None)
  expected = {
    "grid2mesh": graphs.encoders[0],
    "mesh": model_graphs.Bipartite(*graphs.meshes[0].mesh_graph.edges),
    "mesh2grid": graphs.decoders[0],
  }
  for name, edges in expected.items():
    np.testing.assert_array_equal(built[name][0], edges.senders)
    np.testing.assert_array_equal(built[name][1], edges.receivers)


def test_the_steps_on_a_mesh_sum_over_tables(tiny_model):
  """The processor's messages are summed, and its gathers differentiated, over tables of the edges of each mesh node: with
  scatters in their place the results would be the same, only the steps slower."""
  graphs = tiny_model.graphs(tiny_model.mask.values)
  built = []

  def build():
    model = tiny_model.leviathan(mask=tiny_model.mask.values)
    built.extend(edges.indices for edges in model._mesh_graph_structures[0].edges.values())

  hk.transform(build).init(None)
  senders, receivers = graphs.meshes[0].mesh_graph.edges
  num_nodes = len(graphs.meshes[0].mesh_graph.vertices)
  for table, ends in ((built[0].sent_table, senders), (built[0].received_table, receivers)):
    expected = edge_sums.make_edge_table(ends, num_nodes)
    assert expected is not None
    jax.tree.map(np.testing.assert_array_equal, table, expected)


def _hierarchy(tiny_model, splits=(2, 1)) -> model_graphs.ModelGraphs:
  """The graphs of a hierarchy, of two meshes by default, each with only the edges of its own triangles, none of coarser
  levels."""
  meshes = []
  for mesh in map(icosahedral.get_multi_mesh_data, splits):
    edges = faces_to_edges(mesh.mesh_graph.faces)
    meshes.append(dataclasses.replace(mesh, mesh_graph=dataclasses.replace(mesh.mesh_graph, edges=edges)))
  return model_graphs.build(meshes, tiny_model.graphs().grid, 0.6, 1.5)


def _transformed(tiny_model, graphs, steps, decoder="interpolation", **options):
  settings = tiny_model.settings.model_copy(update={"decoder": decoder, "gnn_msg_steps": steps})
  return hk.transform(
    lambda *batch: Leviathan(_settings=settings, _task=tiny_model.task, _graphs=graphs, **options)(*batch)
  )


def _zos(prediction) -> np.ndarray:
  return np.asarray(xarray_jax.unwrap_data(prediction["zos"]), np.float32)


@pytest.mark.parametrize("decoder", ["interpolation", "gnn"])
def test_the_numbering_of_the_mesh_nodes_does_not_matter(tiny_model, decoder):
  """The graph stores hold the nodes in an order that is fast to read: with the same parameters the predictions are those
  of the mesh as it was made, up to the rounding of sums taken in another order."""
  graphs = _hierarchy(tiny_model)
  meshes = [reorder_nodes(mesh, nearby_node_order(mesh.mesh_graph)) for mesh in graphs.meshes]
  reordered = model_graphs.build(meshes, graphs.grid, 0.6, 1.5)
  assert reordered.digest() != graphs.digest()
  models = [_transformed(tiny_model, each, (1, 1, 1), decoder) for each in (graphs, reordered)]
  params = models[0].init(jax.random.PRNGKey(0), *tiny_model.batch)
  expected, got = (_zos(model.apply(params, None, *tiny_model.batch)) for model in models)
  assert np.abs(expected).max() > 0.01
  np.testing.assert_allclose(got, expected, atol=1e-5)


@pytest.mark.parametrize("steps", [1, (1, 1), (1, 1, 1, 1, 1)])
def test_the_steps_match_the_meshes_of_the_graph_store(tiny_model, steps):
  """The steps along the cycle say how many meshes the model has: another number than the graph store's is an error,
  rather than a run on some of the meshes."""
  with pytest.raises(ValueError, match="The graph store has 2 meshes: gnn_msg_steps needs 3"):
    _transformed(tiny_model, _hierarchy(tiny_model), steps).init(jax.random.key(0), *tiny_model.batch)


@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_the_coarser_mesh_extends_the_reach(tiny_model, decoder):
  """With one step before and after, a change at one grid point reaches farther when the coarser mesh runs steps of its
  own: information goes down to it and comes back up. The reach is where the derivative along the change is not zero: the
  difference of two predictions would lose the smallest changes in the rounding."""
  graphs = _hierarchy(tiny_model)
  inputs, targets, forcings = tiny_model.batch
  zos = jnp.asarray(inputs["zos"].values)
  change = jnp.zeros_like(zos).at[..., 2, 3].set(1.0)

  def reached(steps):
    model = _transformed(tiny_model, graphs, steps, decoder)
    params = model.init(jax.random.key(0), inputs, targets, forcings)

    def predict(zos):
      data = xarray_jax.Dataset({"zos": xarray_jax.DataArray(zos, dims=inputs.zos.dims, coords=inputs.zos.coords)})
      return xarray_jax.unwrap_data(model.apply(params, None, data, targets, forcings)["zos"])

    _, derivative = jax.jvp(predict, (zos,), (change,))
    return (np.asarray(derivative) != 0).any(axis=tuple(range(derivative.ndim - 2)))

  without, through_coarse = reached((1, 0, 1)), reached((1, 2, 1))
  assert (through_coarse >= without).all()
  assert through_coarse.sum() > without.sum()


def test_a_coarser_mesh_without_steps_changes_nothing(tiny_model):
  """Without steps on the coarser mesh its state does not change, so it corrects nothing: the model is that of the finer
  mesh alone, whose parameters keep their names."""
  graphs = _hierarchy(tiny_model)
  alone = dataclasses.replace(
    graphs, meshes=graphs.meshes[:1], encoders=graphs.encoders[:1], decoders=graphs.decoders[:1]
  )
  hierarchy, one_mesh = _transformed(tiny_model, graphs, (1, 0, 0)), _transformed(tiny_model, alone, 1)
  params = hierarchy.init(jax.random.key(0), *tiny_model.batch)
  names = one_mesh.init(jax.random.key(0), *tiny_model.batch).keys()
  assert set(names) < set(params)
  assert {"leviathan/~_run_mesh_gnn/mesh_edge_embedder/mesh_edge_embedder_mlp/~/linear_0"} <= set(names)
  expected = one_mesh.apply({name: params[name] for name in names}, None, *tiny_model.batch)
  np.testing.assert_array_equal(_zos(hierarchy.apply(params, None, *tiny_model.batch)), _zos(expected))


@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_the_edges_have_a_latent_size_of_their_own(tiny_model, decoder):
  """Every latent state of the edges, and nothing else, follows edge_latent_size: the embedders and the edge updates of the
  processors, encoders and decoders end at that size, as the messages that the nodes sum; those of the nodes at latent_size."""
  graphs = _hierarchy(tiny_model)
  settings = tiny_model.settings.model_copy(update={"latent_size": 8, "edge_latent_size": 3})
  model = _transformed(dataclasses.replace(tiny_model, settings=settings), graphs, (1, 1, 1), decoder)
  params = model.init(jax.random.key(0), *tiny_model.batch)
  scales = {name: p["scale"].size for name, p in params.items() if "scale" in p}
  edges = {name: size for name, size in scales.items() if "edge" in name or "_messages_" in name}
  assert edges and set(edges.values()) == {3}, edges
  nodes = {name: size for name, size in scales.items() if name not in edges}
  assert nodes and set(nodes.values()) == {8}, nodes
  assert np.isfinite(_zos(model.apply(params, None, *tiny_model.batch))).all()


@pytest.mark.parametrize(
  "options",
  [{"_scan": True, "_remat": True}, {"_edge_chunk_size": 50}],
  ids=["scan", "chunks"],
)
@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_the_memory_options_do_not_change_the_cycle(tiny_model, decoder, options):
  """Scanning, rematerialization and chunks apply to every part of the cycle and keep parameters and predictions. With a
  latent size of 16: the predictions of the tiny model's 4 are so sensitive to rounding that they differ by 1e-4 on some
  processors."""
  graphs = _hierarchy(tiny_model)
  tiny_model = dataclasses.replace(
    tiny_model, settings=tiny_model.settings.model_copy(update={"latent_size": 16, "edge_latent_size": 16})
  )
  plain, other = (_transformed(tiny_model, graphs, (2, 2, 2), decoder, **o) for o in ({}, options))
  params = plain.init(jax.random.key(0), *tiny_model.batch)
  assert jax.tree.map(np.shape, other.init(jax.random.key(0), *tiny_model.batch)) == jax.tree.map(np.shape, params)
  results = [_zos(model.apply(params, None, *tiny_model.batch)) for model in (plain, other)]
  np.testing.assert_allclose(*results, rtol=1e-5, atol=1e-5)


def test_the_gnn_decoder_brings_every_coarser_mesh_back_with_a_message_passing_step(tiny_model):
  """With the gnn decoder, each mesh of a hierarchy takes the result of the next one through a message passing step on the
  graph's decoder edges, which adds an update to its own state: without the update (the scale of the last normalization
  of the node MLP at 0, and no offset) nothing comes back, and the model is that of the finest mesh alone."""
  graphs = _hierarchy(tiny_model, (2, 1, 0))
  alone = dataclasses.replace(
    graphs, meshes=graphs.meshes[:1], encoders=graphs.encoders[:1], decoders=graphs.decoders[:1]
  )
  hierarchy = _transformed(tiny_model, graphs, (1, 1, 1, 1, 0), "gnn")
  params = hierarchy.init(jax.random.key(0), *tiny_model.batch)
  built = {}

  def build():
    model = Leviathan(
      _settings=tiny_model.settings.model_copy(update={"decoder": "gnn", "gnn_msg_steps": (1, 1, 1, 1, 0)}),
      _task=tiny_model.task,
      _graphs=graphs,
    )
    built.update(enumerate(model._mesh_decoder_structures))

  hk.transform(build).init(None)
  for level, structure in built.items():
    (edges,) = structure.edges.values()
    np.testing.assert_array_equal(edges.indices.senders, graphs.decoders[level + 1].senders)
    np.testing.assert_array_equal(edges.indices.receivers, graphs.decoders[level + 1].receivers)
  assert set(built) == {0, 1}

  one_mesh = _transformed(tiny_model, alone, 1, "gnn")
  names = one_mesh.init(jax.random.key(0), *tiny_model.batch).keys()
  expected = _zos(one_mesh.apply({name: params[name] for name in names}, None, *tiny_model.batch))
  assert np.abs(_zos(hierarchy.apply(params, None, *tiny_model.batch)) - expected).max() > 1e-3
  norms = [name for name in params if "mesh1_to_mesh0_gnn" in name and name.endswith("nodes_layer_norm")]
  assert len(norms) == 1
  silent = {**params, norms[0]: jax.tree.map(np.zeros_like, params[norms[0]])}
  np.testing.assert_array_equal(_zos(hierarchy.apply(silent, None, *tiny_model.batch)), expected)


@pytest.mark.parametrize(
  ("steps", "message"),
  [((4, 8), "2 n - 1"), ((0, 0, 0), "not all 0")],
)
def test_steps_that_are_no_cycle_fail(steps, message):
  """An even number of steps or no steps at all fail when read."""
  with pytest.raises(ValueError, match=message):
    LeviathanConfig(latent_size=8, edge_latent_size=8, gnn_msg_steps=steps, hidden_layers=1)


def test_forcings_without_grid_dimensions(tiny_model):
  """Forcings that are not on the grid (e.g. only year progress, a function of time) are broadcast to the grid points,
  as inputs are: stacking them alone failed with a KeyError on `lat`."""
  inputs, targets, _ = tiny_model.batch
  year_progress = xr.DataArray(
    np.full((tiny_model.batch_size, 1), 0.25, dtype=np.float32), dims=("batch", "time"), coords={"time": targets.time}
  )
  forcings = xr.Dataset({"year_progress_sin": year_progress})
  task = tiny_model.task.model_copy(update={"forcing_variables": ("year_progress_sin",)})

  def predict(inputs, targets, forcings):
    model = Leviathan(_settings=tiny_model.settings, _task=task, _graphs=tiny_model.graphs())
    return model(inputs, targets, forcings)

  transformed = hk.transform(predict)
  params = transformed.init(jax.random.key(0), inputs, targets, forcings)
  predictions = transformed.apply(params, None, inputs, targets, forcings)
  assert predictions["zos"].shape == targets["zos"].shape


def test_outputs_follow_the_targets(tiny_model):
  """The decoder's output size comes from the targets: one channel per level of a variable with depth, one for a
  variable without, whatever their names (before, from hard-coded lists of dataset variables, which failed on the
  names of another dataset)."""
  inputs, targets, forcings = tiny_model.batch
  rng = np.random.default_rng(1)
  tracer = xr.DataArray(
    rng.normal(size=(tiny_model.batch_size, 1, 2, tiny_model.lat.size, tiny_model.lon.size)).astype(np.float32),
    dims=("batch", "time", "level", "lat", "lon"),
    coords={"time": targets.time, "level": [0, 1], "lat": tiny_model.lat, "lon": tiny_model.lon},
  )
  targets = targets.assign(tracer=tracer)
  task = tiny_model.task.model_copy(update={"target_variables": ("zos", "tracer"), "levels": (0, 1)})

  def predict(inputs, targets, forcings):
    model = Leviathan(_settings=tiny_model.settings, _task=task, _graphs=tiny_model.graphs())
    return model(inputs, targets, forcings)

  transformed = hk.transform(predict)
  params = transformed.init(jax.random.key(0), inputs, targets, forcings)
  predictions = transformed.apply(params, None, inputs, targets, forcings)
  for name in ("zos", "tracer"):
    assert predictions[name].dims == targets[name].dims, name
    assert predictions[name].shape == targets[name].shape, name
    assert np.isfinite(np.asarray(xarray_jax.unwrap_data(predictions[name]))).all(), name


def test_grid_nodes_without_decoder_edges_are_predicted(tiny_model):
  """A grid node that the GNN decoder leaves out (too far from the mesh) still gets a finite prediction, from the update of
  its own state, and the other nodes are predicted as before. The decoder's edge lengths are normalized by a fixed
  factor: by default they are divided by the longest decoder edge, which leaving a node out may change."""
  inputs, targets, forcings = tiny_model.batch
  graphs = tiny_model.graphs()
  decoder = graphs.decoders[0]
  assert decoder.weights is not None
  partial = model_graphs.Bipartite(decoder.senders[3:], decoder.receivers[3:], decoder.weights[3:])
  settings = tiny_model.settings.model_copy(update={"decoder": "gnn", "mesh2grid_edge_normalization_factor": 1.0})

  def predict(inputs, targets, forcings, decoder):
    model = Leviathan(
      _settings=settings,
      _task=tiny_model.task,
      _graphs=dataclasses.replace(graphs, decoders=[decoder]),
    )
    return model(inputs, targets, forcings)

  full = hk.transform(lambda i, t, f: predict(i, t, f, decoder))
  params = full.init(jax.random.key(0), inputs, targets, forcings)
  partial_predictions = hk.transform(lambda i, t, f: predict(i, t, f, partial)).apply(
    params, None, inputs, targets, forcings
  )
  full_predictions = np.asarray(xarray_jax.unwrap_data(full.apply(params, None, inputs, targets, forcings)["zos"]))
  partial_zos = np.asarray(xarray_jax.unwrap_data(partial_predictions["zos"]))
  assert np.isfinite(partial_zos).all()
  # Grid node 0 is the first unmasked point (row-major): only its prediction changes.
  mask = np.asarray(graphs.grid.mask)
  changed = np.zeros(mask.shape, bool)
  changed[np.unravel_index(graphs.grid_points[0], mask.shape)] = True
  np.testing.assert_allclose(partial_zos[..., ~changed], full_predictions[..., ~changed], rtol=1e-6, atol=1e-6)
  assert not np.allclose(partial_zos[..., changed], full_predictions[..., changed])


# Two equivalent computations in float32 (scanned or unrolled processor) compile to different
# operation orders, and runners with other CPUs reduce in other orders: predictions of order 0.1-1 then differ by a few
# 1e-6 (CI, Nov 2026: 3e-6 on 0.0435, relative 7e-5, in 1 of 384 values, on some runs only). A real difference (wrong or
# swapped parameters, missing nodes) is of order 1.
FLOAT32_RTOL, FLOAT32_ATOL = 1e-4, 1e-5


@pytest.mark.parametrize("options", [{"_remat": True}, {"_edge_chunk_size": 50}], ids=["remat", "edge_chunks"])
def test_scan_and_unrolled_processor_are_interchangeable(tiny_model, options):
  """The scanned and unrolled processors (and with rematerialization or edge chunks) have the same parameters and give
  the same predictions with them, so checkpoints work with either."""
  inputs, targets, forcings = tiny_model.batch
  unrolled = hk.transform(lambda i, t, f: tiny_model.leviathan(scan=False)(i, t, f))
  scanned = hk.transform(lambda i, t, f: tiny_model.leviathan(scan=True, **options)(i, t, f))
  params = unrolled.init(jax.random.key(0), inputs, targets, forcings)
  assert jax.tree.structure(scanned.init(jax.random.key(0), inputs, targets, forcings)) == jax.tree.structure(params)

  expected = unrolled.apply(params, None, inputs, targets, forcings)
  actual = scanned.apply(params, None, inputs, targets, forcings)
  np.testing.assert_allclose(actual["zos"].data, expected["zos"].data, rtol=FLOAT32_RTOL, atol=FLOAT32_ATOL)


def _gradient(tiny_model, **options):
  """The gradient of a scalar of the predictions, as a function of the parameters, and parameters."""
  batch = tiny_model.batch

  def loss(inputs, targets, forcings):
    predictions = tiny_model.leviathan(scan=True, _remat=True, **options)(inputs, targets, forcings)
    return xarray_jax.unwrap_data((predictions["zos"] ** 2).sum())

  model = hk.transform(loss)
  return jax.grad(lambda params: model.apply(params, None, *batch)), model.init(jax.random.key(0), *batch)


def test_prevent_cse_keeps_the_recomputation(tiny_model):
  """XLA merges the recomputation of the blocks outside the scan with their forward pass, and then keeps the activations
  that remat should discard. With prevent_cse the compiled program has the matrix products of both passes."""

  def matrix_products(prevent_cse: bool) -> int:
    gradient, params = _gradient(tiny_model, _prevent_cse=prevent_cse)
    return len(re.findall(r" = \S+ dot\(", str(jax.jit(gradient).lower(params).compile().as_text())))

  assert matrix_products(True) > matrix_products(False)


@pytest.mark.parametrize(("offload", "compress", "expected"), [(False, False, 0), (True, False, 8), (True, True, 16)])
def test_the_step_inputs_of_every_graph_are_offloaded(tiny_model, offload, compress, expected):
  """The encoder and the GNN decoder are message passing steps too: with offloading, the features of their two node sets and
  of their edges go to the host, as those of the nodes and edges of the processor (3 + 2 + 3 arrays). Compressed, each is
  two arrays, the values and the scales."""
  tiny_model = dataclasses.replace(tiny_model, settings=tiny_model.settings.model_copy(update={"decoder": "gnn"}))
  policy = get_policy(PolicyConfig(offload_step_inputs=offload, compress_step_inputs=compress))
  gradient, params = _gradient(tiny_model, _policy=policy, _compress_step_inputs=compress)

  def transfers(jaxpr) -> int:
    here = sum(e.primitive.name == "device_put" and "Host" in str(e.params["devices"]) for e in jaxpr.eqns)
    return here + sum(transfers(inner) for inner in subjaxprs(jaxpr))

  assert transfers(jax.make_jaxpr(gradient)(params).jaxpr) == expected


@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_compressed_step_inputs_in_bfloat16(tiny_model, decoder):
  """In a model that runs in bfloat16 the recomputation from the compressed step inputs runs in bfloat16 too: it happens
  outside the context that casts the parameters, and in float32 it would take twice the memory. The gradients are float32,
  as the parameters, and near those without compression."""
  model = dataclasses.replace(tiny_model, settings=tiny_model.settings.model_copy(update={"decoder": decoder}))

  def gradient(compress: bool):
    options = {"_policy": get_policy(PolicyConfig(compress_step_inputs=compress)), "_compress_step_inputs": compress}
    transformed = hk.transform(
      lambda *batch: xarray_jax.unwrap_data(
        (Bfloat16Cast(model.leviathan(scan=True, _remat=True, **options))(*batch)["zos"] ** 2).sum(), require_jax=True
      )
    )
    params = transformed.init(jax.random.key(0), *model.batch)
    return jax.grad(lambda params: transformed.apply(params, None, *model.batch)), params

  def products(jaxpr) -> set[str]:
    here = {str(e.outvars[0].aval.dtype) for e in jaxpr.eqns if e.primitive.name == "dot_general"}
    return here.union(*(products(inner) for inner in subjaxprs(jaxpr)))

  (exact, params), (compressed, _) = gradient(False), gradient(True)
  assert products(jax.make_jaxpr(compressed)(params).jaxpr) == {"bfloat16"}
  a, b = (np.concatenate([np.ravel(x) for x in jax.tree.leaves(jax.jit(f)(params))]) for f in (exact, compressed))
  assert a.dtype == b.dtype == np.float32
  assert 0 < np.linalg.norm(a - b) < 0.05 * np.linalg.norm(a)


@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_compressed_step_inputs_let_the_gradient_reach_the_input_fields(tiny_model, decoder):
  """The rounding of the step inputs, whose derivative is zero, must not stop the gradient of the input fields: training
  on several autoregressive steps goes through it. With compression it stays near the exact one (this model, untrained and
  4 features wide, is more sensitive than a real one); lost, its error would be 1."""
  model = dataclasses.replace(tiny_model, settings=tiny_model.settings.model_copy(update={"decoder": decoder}))
  inputs, targets, forcings = model.batch

  def gradient(compress: bool):
    options = {"_policy": get_policy(PolicyConfig(compress_step_inputs=compress)), "_compress_step_inputs": compress}
    transformed = hk.transform(lambda *batch: model.leviathan(scan=True, _remat=True, **options)(*batch))
    params = transformed.init(jax.random.key(0), *model.batch)

    def loss(zos):
      fields = inputs.assign(zos=(inputs["zos"].dims, xarray_jax.wrap(zos)))
      return xarray_jax.unwrap_data((transformed.apply(params, None, fields, targets, forcings)["zos"] ** 2).sum())

    return np.asarray(jax.jit(jax.grad(loss))(inputs["zos"].values))

  exact, compressed = gradient(False), gradient(True)
  assert 0 < np.linalg.norm(compressed - exact) < 0.25 * np.linalg.norm(exact)


@pytest.mark.parametrize("tables", [False, True])
def test_the_messages_are_summed_in_float32(tiny_model, monkeypatch, tables):
  """In a model that runs in bfloat16, the encoder and the processor add up the messages of each node in float32, which
  rounds less and is faster on some GPUs: with scatters, and over tables of the edges of each node, which leave none."""
  if not tables:
    monkeypatch.setattr(edge_sums, "MAX_ENTRIES_PER_EDGE", 0)
  settings = tiny_model.settings.model_copy(update={"decoder": "interpolation"})
  model = dataclasses.replace(tiny_model, settings=settings)
  transformed = hk.transform(
    lambda *batch: xarray_jax.unwrap_data(Bfloat16Cast(model.leviathan())(*batch)["zos"], require_jax=True)
  )
  params = transformed.init(jax.random.key(0), *model.batch)

  def sums(jaxpr) -> list[tuple[str, str]]:
    # A sum over a table reduces [nodes, edges of a node, batch, latent_size] along its second axis.
    here = [
      (e.primitive.name, str(e.outvars[0].aval.dtype))
      for e in jaxpr.eqns
      if e.primitive.name == "scatter-add"
      or (e.primitive.name == "reduce_sum" and e.params["axes"] == (1,) and e.invars[0].aval.ndim == 4)
    ]
    return here + [found for inner in subjaxprs(jaxpr) for found in sums(inner)]

  found = set(sums(jax.make_jaxpr(transformed.apply)(params, None, *model.batch).jaxpr))
  assert found == {("reduce_sum" if tables else "scatter-add", "float32")}


def test_grid_nodes_are_the_unmasked_points(tiny_model):
  """Only the unmasked points of the graphs' grid are grid nodes: the inputs at masked points do not reach any
  prediction, and the predictions there are zero (the Mask wrapper sets them to the fill value)."""
  inputs, targets, forcings = tiny_model.batch
  mask = tiny_model.mask.values
  transformed = hk.transform(lambda i, t, f: tiny_model.leviathan(mask=mask)(i, t, f))
  params = transformed.init(jax.random.key(0), inputs, targets, forcings)
  predictions = np.asarray(transformed.apply(params, None, inputs, targets, forcings)["zos"].data)

  land_changed = inputs.copy(deep=True)
  land_changed["zos"].values[..., ~mask] = 1e3
  changed = np.asarray(transformed.apply(params, None, land_changed, targets, forcings)["zos"].data)
  np.testing.assert_array_equal(changed, predictions)
  np.testing.assert_array_equal(predictions[..., ~mask], 0.0)
  assert np.all(predictions[..., mask] != 0.0)


def test_mesh_nodes_are_embedded_from_their_positions_only(tiny_model):
  """The mesh node embedder sees the 4 position features of the mesh nodes, not zeros for the grid node input channels
  (upstream GraphCast's padding, which changed only the initialization)."""
  inputs, targets, forcings = tiny_model.batch
  transformed = hk.transform(lambda i, t, f: tiny_model.leviathan()(i, t, f))
  params = transformed.init(jax.random.key(0), inputs, targets, forcings)
  (name,) = [name for name in params if "mesh_node_embedder" in name and name.endswith("linear_0")]
  assert params[name]["w"].shape[0] == 4


def test_the_interpolating_decoder_predicts_without_the_mesh_where_nothing_is_decoded(tiny_model):
  """With the interpolating decoder the model has no parameters of the mesh2grid network, gives finite predictions of the
  targets, and a grid point without decoder edges is still predicted, from its own state: a change of the inputs there
  changes its prediction, one of the inputs elsewhere does not."""
  inputs, targets, forcings = tiny_model.batch
  graphs = tiny_model.graphs()
  decoder = graphs.decoders[0]
  assert decoder.weights is not None
  partial = model_graphs.Bipartite(decoder.senders[3:], decoder.receivers[3:], decoder.weights[3:])
  settings = tiny_model.settings.model_copy(update={"decoder": "interpolation"})

  def predict(inputs, targets, forcings):
    model = Leviathan(
      _settings=settings, _task=tiny_model.task, _graphs=dataclasses.replace(graphs, decoders=[partial]), _remat=True
    )
    return model(inputs, targets, forcings)

  transformed = hk.transform(predict)
  params = transformed.init(jax.random.key(0), inputs, targets, forcings)
  assert not [name for name in params if "mesh2grid_gnn" in name or "mesh2grid_edge" in name]

  def zos(inputs):
    return np.asarray(xarray_jax.unwrap_data(transformed.apply(params, None, inputs, targets, forcings)["zos"]))

  left_out = np.zeros(graphs.grid.mask.shape, bool)
  left_out[np.unravel_index(graphs.grid_points[0], left_out.shape)] = True
  predictions = zos(inputs)
  assert np.isfinite(predictions).all()
  changed_there, changed_elsewhere = inputs.copy(deep=True), inputs.copy(deep=True)
  changed_there["zos"].values[..., left_out] += 1.0
  changed_elsewhere["zos"].values[..., ~left_out] += 1.0
  assert not np.allclose(zos(changed_there)[..., left_out], predictions[..., left_out])
  np.testing.assert_allclose(zos(changed_elsewhere)[..., left_out], predictions[..., left_out], rtol=1e-5, atol=1e-6)


def test_the_edge_normalization_belongs_to_the_gnn_decoder():
  """A setting that the interpolating decoder would ignore is an error."""
  with pytest.raises(ValueError, match="gnn decoder only"):
    LeviathanConfig(
      latent_size=8,
      edge_latent_size=8,
      gnn_msg_steps=1,
      hidden_layers=1,
      decoder="interpolation",
      mesh2grid_edge_normalization_factor=1.0,
    )
