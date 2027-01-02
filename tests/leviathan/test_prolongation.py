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
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mobydick.graphs import icosahedral, model_graphs
from mobydick.leviathan.prolongation import correct, decoder_rows, interpolate

# A coarse mesh of 5 nodes in a plane and 4 finer nodes: node 2 has no decoder edges, node 3 is on a vertex. The receivers
# are not in order.
COARSE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [5.0, 5.0]])
DECODER = model_graphs.Bipartite(
  senders=np.array([3, 1, 2, 0, 1, 2, 0, 1, 2]),
  receivers=np.array([3, 3, 3, 0, 0, 0, 1, 1, 1]),
  weights=np.array([1.0, 0.0, 0.0, 0.5, 0.25, 0.25, 0.2, 0.2, 0.6]),
)
FINE = np.array([[0.25, 0.25], [0.2, 0.6], [np.nan, np.nan], [1.0, 1.0]])


def test_a_linear_field_is_interpolated_exactly():
  """Latent features that are linear in the position are reproduced at the finer nodes, and nodes without decoder edges get
  0: the weights go with their vertices, whatever the order of the edges."""

  def field(positions):
    return np.stack([positions[:, 0], 1 + 2 * positions[:, 0] - 3 * positions[:, 1]], axis=-1)[:, None]

  expected = np.where(np.isnan(FINE[:, :1, None]), 0.0, field(FINE))
  actual = interpolate(decoder_rows(DECODER), jnp.asarray(field(COARSE), jnp.float32), len(FINE))
  np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_the_weights_are_not_rounded_to_bfloat16():
  """The interpolation runs in float32, whatever the type of the state, and returns the type of the state."""
  weights = np.array([0.501, 0.499, 0.0])  # In bfloat16: 0.5 and 0.5.
  decoder = model_graphs.Bipartite(np.array([0, 1, 2]), np.zeros(3, int), weights)
  values = jnp.asarray([[[1024.0]], [[-1024.0]], [[0.0]]], jnp.bfloat16)
  result = interpolate(decoder_rows(decoder), values, 1)
  assert result.dtype == jnp.bfloat16
  np.testing.assert_allclose(result.astype(jnp.float32), 2.048, rtol=2**-8)


def test_the_gradient_is_summed_in_float32():
  """The gradient at a coarse node is the sum over the finer nodes it decodes. In bfloat16 a sum of ones stops at 256, as
  adding 1 no longer changes it: a mesh node with many grid points would get a wrong gradient."""
  num_fine = 1000
  decoder = model_graphs.Bipartite(
    np.tile([0, 1, 2], num_fine), np.repeat(np.arange(num_fine), 3), np.tile([1.0, 0.0, 0.0], num_fine)
  )
  values = jnp.ones((3, 1, 1), jnp.bfloat16)
  _, pullback = jax.vjp(lambda v: interpolate(decoder_rows(decoder), v, num_fine), values)
  (gradient,) = pullback(jnp.ones((num_fine, 1, 1), jnp.bfloat16))
  assert gradient.dtype == jnp.bfloat16
  np.testing.assert_allclose(gradient[:, 0, 0].astype(jnp.float32), [num_fine, 0.0, 0.0], rtol=2**-8)


def _correct(fine, before, after, decoder):
  transformed = hk.transform(lambda *states: correct(*states, decoder_rows(decoder), name="prolongation"))
  params = transformed.init(jax.random.key(0), fine, before, after)
  return transformed.apply(params, None, fine, before, after), params


def test_only_the_change_of_the_coarser_level_corrects_the_finer_one():
  """A coarser level that leaves its state as it came gives no correction, whatever the state: this is the multigrid
  correction, not the interpolation of the coarse state. A change reaches the decoded nodes only."""
  rng = np.random.default_rng(0)
  fine, before = rng.normal(size=(4, 2, 6)).astype(np.float32), rng.normal(size=(5, 2, 3)).astype(np.float32)
  unchanged, params = _correct(fine, before, before, DECODER)
  np.testing.assert_array_equal(unchanged, fine)
  assert jax.tree.map(np.shape, params) == {"prolongation": {"w": (3, 6)}, "prolongation_layer_norm": {"scale": (6,)}}
  corrected, _ = _correct(fine, before, before + 1.0, DECODER)
  np.testing.assert_array_equal(corrected[2], fine[2])
  assert (np.abs(corrected - fine)[[0, 1, 3]].max(axis=(1, 2)) > 1e-3).all()


def test_the_correction_is_bounded():
  """However much the coarser level's state changes, the correction has the size of the other updates of a latent state:
  without the normalization, the output layer's activations saturated and most trainings stopped learning."""
  rng = np.random.default_rng(0)
  fine, before = np.zeros((4, 2, 64), np.float32), rng.normal(size=(5, 2, 64)).astype(np.float32)
  corrected, _ = _correct(fine, before, before + 1e3 * rng.normal(size=before.shape).astype(np.float32), DECODER)
  assert np.sqrt(np.mean(np.square(corrected), axis=-1)).max() < 1.01


@pytest.mark.parametrize("level", [0, 1])
def test_every_decoder_of_a_hierarchy_is_a_prolongation(tiny_model, level):
  """The same function serves mesh to grid and coarser mesh to finer mesh, with the decoders of the graph store: a
  constant change gives a constant correction at every decoded node."""
  meshes = [icosahedral.get_multi_mesh_data(splits) for splits in (2, 1)]
  graphs = model_graphs.build(meshes, tiny_model.graphs().grid, 0.6, 1.5)
  decoder = graphs.decoders[level]
  num_senders = len(meshes[level].mesh_graph.vertices)
  num_receivers = len(graphs.grid_points) if level == 0 else len(meshes[0].mesh_graph.vertices)
  result = interpolate(decoder_rows(decoder), jnp.ones((num_senders, 1, 2)), num_receivers)
  decoded = np.isin(np.arange(num_receivers), decoder.receivers)
  np.testing.assert_allclose(result, np.broadcast_to(decoded[:, None, None], result.shape), atol=1e-6)


def test_a_decoder_without_weights_cannot_interpolate():
  """The weights are optional in the graphs: without them the interpolation says what is missing."""
  decoder = model_graphs.Bipartite(DECODER.senders, DECODER.receivers)
  with pytest.raises(ValueError, match="weights of the decoder"):
    interpolate(decoder_rows(decoder), jnp.zeros((5, 1, 2)), 4)
