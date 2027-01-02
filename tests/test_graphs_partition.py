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
"""Tests of the partitions of a model's graphs, and of the gradients that the model computes on them part by part, on one
device or on several."""

import dataclasses

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from mobydick.geometry.grid import Grid
from mobydick.graphs import icosahedral, model_graphs
from mobydick.graphs.mesh import faces_to_edges
from mobydick.graphs.partition import Part, cut_mesh, partition
from mobydick.leviathan.config import LeviathanConfig
from mobydick.leviathan.model import Leviathan
from mobydick.predictors import autoregressive
from mobydick.predictors.casting import Bfloat16Cast
from mobydick.task import Task
from mobydick.training.config import PolicyConfig
from mobydick.training.parallel import data_parallel
from mobydick.training.predictor import get_policy
from mobydick.xarray_utils import xarray_jax

LAT, LON = np.arange(-80.0, 81.0, 15.0), np.arange(0.0, 360.0, 15.0)
STEPS = (1, 1, 1)
TASK = Task(
  input_variables=("zos",), target_variables=("zos",), forcing_variables=("2t",), levels=(0,), input_duration="1D"
)


def _graphs(splits) -> model_graphs.ModelGraphs:
  """Meshes fine enough for the parts to be much smaller than the whole, on a grid with land that no edge crosses."""
  meshes = []
  for mesh in map(icosahedral.get_multi_mesh_data, splits):
    edges = faces_to_edges(mesh.mesh_graph.faces)
    meshes.append(dataclasses.replace(mesh, mesh_graph=dataclasses.replace(mesh.mesh_graph, edges=edges)))
  mask = np.ones((LAT.size, LON.size), bool)
  mask[3:6, 2:6] = False
  return model_graphs.build(meshes, Grid(lat=LAT, lon=LON, mask=mask), 0.6, 1.5)


@pytest.fixture(scope="module")
def graphs():
  return _graphs((4, 3))


@pytest.fixture(scope="module")
def whole(graphs):
  """The loss and the gradients on the whole graphs."""
  return _run(graphs, ())


def _batch(num_steps: int = 1):
  rng = np.random.default_rng(0)

  def field(days):
    return xr.DataArray(
      rng.normal(size=(2, len(days), LAT.size, LON.size)).astype(np.float32),
      dims=("batch", "time", "lat", "lon"),
      coords={"time": np.array(days, dtype="timedelta64[D]"), "lat": LAT, "lon": LON},
    )

  days = list(range(1, num_steps + 1))
  return xr.Dataset({"zos": field([0])}), xr.Dataset({"zos": field(days)}), xr.Dataset({"2t": field(days)})


def _run(graphs, parts, decoder="interpolation", steps=STEPS, num_steps=1, wrap=lambda predictor: predictor, **options):
  """The loss of the model and its gradients with respect to the parameters and the input field."""
  settings = LeviathanConfig(latent_size=16, edge_latent_size=8, hidden_layers=1, gnn_msg_steps=steps, decoder=decoder)
  inputs, targets, forcings = _batch(num_steps)

  def loss(zos, targets, forcings):
    model = Leviathan(_settings=settings, _task=TASK, _graphs=graphs, _gradient_parts=parts, _remat=True, **options)
    field = xarray_jax.DataArray(zos, dims=inputs["zos"].dims, coords=inputs["zos"].coords)
    predictor = autoregressive.Predictor(wrap(model), gradient_checkpointing=True)
    value, _ = predictor.loss(xarray_jax.Dataset({"zos": field}), targets, forcings)
    return xarray_jax.unwrap_data(value, require_jax=True).mean()

  model = hk.without_apply_rng(hk.transform(loss))
  zos = jnp.asarray(inputs["zos"].values)
  # On one step, as training does: Haiku cannot make the parameters inside the loop over several.
  params = model.init(jax.random.key(0), zos, *_batch()[1:])
  return jax.jit(jax.value_and_grad(model.apply, argnums=(0, 1)))(params, zos, targets, forcings)


def _error(actual, expected) -> float:
  """The largest relative error of an array of the gradients: an error in the smallest would not show in their norm."""
  errors = jax.tree.map(lambda a, b: np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6), actual, expected)
  return max(jax.tree.leaves(errors))


def test_every_grid_node_belongs_to_one_part(graphs):
  """The gradients of the parts add up to the whole one only if each output is counted once. The parts are smaller than
  the graphs, or the other tests would compare the model with itself."""
  parts = partition(graphs, STEPS, 4)
  np.testing.assert_array_equal(
    np.sort(np.concatenate([part.outputs for part in parts])), np.arange(len(graphs.grid_points))
  )
  for part in parts:
    assert np.isin(part.outputs, part.grid_nodes).all()
    assert len(part.mesh_nodes[0]) < 0.6 * len(graphs.meshes[0].mesh_graph.vertices)


def test_the_parts_of_the_mesh_are_about_as_large_and_always_the_same(graphs):
  """The largest part sets the memory and the time, and the processes of a run must cut the mesh in the same way."""
  mesh = graphs.meshes[0].mesh_graph
  parts = cut_mesh(mesh, 3)
  np.testing.assert_allclose(np.bincount(parts), len(mesh.vertices) / 3, rtol=0.05)
  np.testing.assert_array_equal(cut_mesh(mesh, 3), parts)


def test_the_steps_must_be_those_of_the_meshes(graphs):
  """Settings for another number of meshes fail with a message, before the model checks them."""
  with pytest.raises(ValueError, match="2 meshes need 3 numbers of steps"):
    partition(graphs, (8,), 2)


@pytest.mark.parametrize(
  ("splits", "steps", "decoder"),
  [
    ((4,), 2, "gnn"),
    ((4, 3), (1, 1, 1), "gnn"),
    ((4, 3), (0, 2, 1), "interpolation"),
    ((4, 3, 2), (1, 1, 0, 1, 1), "interpolation"),
  ],
)
def test_the_gradients_by_parts_are_those_of_the_whole(splits, steps, decoder):
  """With one mesh and with hierarchies, also without steps on some of them; the loss is the same number."""
  graphs = _graphs(splits)
  cycle_steps = (steps,) if isinstance(steps, int) else steps
  loss, gradients = _run(graphs, (), decoder, steps)
  loss_by_parts, gradients_by_parts = _run(graphs, partition(graphs, cycle_steps, 3), decoder, steps)
  np.testing.assert_allclose(loss_by_parts, loss, rtol=1e-6)
  assert _error(gradients_by_parts, gradients) < 1e-4


@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_a_part_may_be_empty(graphs, decoder):
  """A part can lack edges of a kind, or all of them: it adds nothing, and the others still fit in one loop with it."""
  _, expected = _run(graphs, (), decoder)
  none = np.array([], int)
  levels, parts = graphs.num_levels, partition(graphs, STEPS, 2)
  empty = Part(none, none, [none] * levels, [none] * levels, [none] * levels, [none] * levels)
  _, actual = _run(graphs, [empty, *parts], decoder)
  assert _error(actual, expected) < 1e-4


@pytest.mark.parametrize("options", [{"_scan": True}, {"_edge_chunk_size": 500}, {"_prevent_cse": True}])
def test_the_memory_options_work_with_parts(graphs, whole, options):
  _, expected = whole
  _, actual = _run(graphs, partition(graphs, STEPS, 2), **options)
  assert _error(actual, expected) < 1e-4


def test_the_gradients_by_parts_go_through_autoregressive_steps(graphs):
  """Each step is split on its own: the gradient of a later step reaches the earlier ones through the predictions."""
  _, expected = _run(graphs, (), num_steps=3)
  _, actual = _run(graphs, partition(graphs, STEPS, 2), num_steps=3)
  assert _error(actual, expected) < 1e-4


def test_the_production_options_work_with_parts(graphs):
  """In bfloat16, with a scan and step inputs in 8 bits kept on the host, whose rounding changes the gradients a little:
  those by parts are as near to those of the whole as rounding allows, and float32 as the parameters."""
  policy = PolicyConfig(offload_step_inputs=True, compress_step_inputs=True)
  options = {"_policy": get_policy(policy), "_compress_step_inputs": True, "_scan": True, "_prevent_cse": True}
  loss, expected = _run(graphs, (), wrap=Bfloat16Cast, num_steps=2, **options)
  loss_by_parts, actual = _run(graphs, partition(graphs, STEPS, 2), wrap=Bfloat16Cast, num_steps=2, **options)
  assert loss_by_parts == loss
  assert {leaf.dtype for leaf in jax.tree.leaves(actual)} == {np.dtype(np.float32)}
  actual, expected = (np.concatenate([np.ravel(x) for x in jax.tree.leaves(tree)]) for tree in (actual, expected))
  assert np.linalg.norm(actual - expected) < 0.05 * np.linalg.norm(expected)


def test_a_halo_one_step_too_small_changes_the_gradients(graphs, whole):
  """The halo has to follow every step: parts made for fewer are wrong, and the comparison sees it."""
  _, expected = whole
  _, actual = _run(graphs, partition(graphs, (0, 1, 1), 2))
  assert _error(actual, expected) > 1e-3


@pytest.mark.parametrize("check_vma", [False, True])
@pytest.mark.parametrize(
  ("decoder", "production"), [("gnn", False), ("interpolation", True)], ids=["exact", "production_options"]
)
def test_devices_that_share_windows_give_the_gradients_of_one(graphs, decoder, production, check_vma):
  """A batch of 2 over 2 x 2 devices, each with one window and half of the ocean, on 2 autoregressive steps: the loss and the
  gradients are those of the whole model. No device runs the whole graphs, also to make the parameters."""
  settings = LeviathanConfig(latent_size=16, edge_latent_size=8, hidden_layers=1, gnn_msg_steps=STEPS, decoder=decoder)
  policy = PolicyConfig(offload_step_inputs=production, compress_step_inputs=production)
  options = {"_policy": get_policy(policy), "_compress_step_inputs": production, "_scan": production}
  data, parts = _batch(2), partition(graphs, STEPS, 2)

  def loss_of(device_parts):
    def loss(data, _):
      model = Leviathan(
        _settings=settings,
        _task=TASK,
        _graphs=graphs,
        _remat=True,
        _prevent_cse=True,
        _device_parts=device_parts,
        **options,
      )
      predictor = autoregressive.Predictor(Bfloat16Cast(model, enabled=production), gradient_checkpointing=True)
      value, diagnostics = predictor.loss(*data)
      return xarray_jax.unwrap_data(value, require_jax=True), xarray_jax.jax_vars(diagnostics)

    return hk.transform(loss)

  whole, shared = loss_of(()), loss_of(parts)
  params = whole.init(jax.random.key(0), _batch(1), None)
  jax.tree.map(np.testing.assert_array_equal, shared.init(jax.random.key(0), _batch(1), None), params)
  loss, expected = jax.jit(jax.value_and_grad(lambda p: whole.apply(p, None, data, None)[0].mean()))(params)

  mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("batch", "space"), axis_types=(AxisType.Explicit,) * 2)
  parallel = data_parallel(shared.apply, mesh, check_vma=check_vma)
  sharded = jax.device_put(data, NamedSharding(mesh, P("batch")))
  with jax.sharding.set_mesh(mesh):
    shared_loss, actual = jax.jit(
      jax.value_and_grad(lambda p, data: parallel(p, jax.random.key(1), data, None)[0].mean())
    )(params, sharded)
  np.testing.assert_allclose(shared_loss, loss, rtol=2e-2 if production else 1e-6)
  if production:  # Rounding: see the test above.
    actual, expected = (np.concatenate([np.ravel(x) for x in jax.tree.leaves(tree)]) for tree in (actual, expected))
    assert np.linalg.norm(actual - expected) < 0.05 * np.linalg.norm(expected)
  else:
    assert _error(actual, expected) < 1e-4
