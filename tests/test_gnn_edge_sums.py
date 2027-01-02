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
"""Tests of the gathers and sums between nodes and edges (edge_sums.py) against plain indexing and scatters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mobydick.gnn import edge_sums
from mobydick.graphs import icosahedral

# Edges in no order; node 3 has none, node 0 the most.
NODES, NUM_NODES = np.array([2, 0, 1, 0, 4, 2, 0]), 5


def _features(num_rows, seed=0):
  return jax.random.normal(jax.random.key(seed), (num_rows, 1, 3))


def test_table_lists_the_edges_of_each_node():
  """Every edge appears once, in the row of its node; the rest of a row holds the number of edges, which is no edge."""
  table = edge_sums.make_edge_table(NODES, NUM_NODES)
  assert table is not None and len(table) == 1
  np.testing.assert_array_equal(table[0], [[1, 3, 6], [2, 7, 7], [0, 5, 7], [7, 7, 7], [4, 7, 7]])


def test_no_table_for_uneven_nodes():
  """A node with most of the edges would make the table many times larger than the edges: the sum stays a scatter."""
  assert edge_sums.make_edge_table(np.zeros(10, int), 100) is None


def test_table_changes_no_result():
  """With and without the table, gathers and sums give the same values and derivatives, forward, backward and of second
  order: each is written as the transpose of the other, and a wrong transpose would only show in the gradients."""
  table = edge_sums.make_edge_table(NODES, NUM_NODES)
  nodes, edges = _features(NUM_NODES), _features(len(NODES), 1)

  def results(table):
    def gathered(x):
      return edge_sums.gather(x, NODES, table)

    def summed(x):
      return edge_sums.sum_edges(x, NODES, NUM_NODES, table)

    out = []
    for fn, x in ((gathered, nodes), (summed, edges)):

      def loss(x, fn=fn):
        return (jnp.sin(fn(x)) ** 2).sum()

      hessian_product = jax.jvp(jax.grad(loss), (x,), (jnp.cos(x),))[1]
      out += [fn(x), jax.jvp(fn, (x,), (jnp.cos(x),))[1], jax.grad(loss)(x), hessian_product]
    return out

  for with_table, without in zip(results(table), results(None), strict=True):
    np.testing.assert_allclose(with_table, without, atol=1e-6)


def test_multi_mesh_sums_over_a_table():
  """In the icosahedral multi-mesh the nodes of the coarse levels have several times more edges than the others: they still
  get a table, whose sums, made in several blocks of columns, are those of the scatter."""
  mesh = icosahedral.get_multi_mesh_data(6).mesh_graph
  receivers, num_nodes = np.asarray(mesh.edges[1]), len(mesh.vertices)
  table = edge_sums.make_edge_table(receivers, num_nodes)
  assert table is not None and [block.shape[1] for block in table] == [16, 16, 4]
  edges = _features(len(receivers))
  with_table, without = (edge_sums.sum_edges(edges, receivers, num_nodes, t) for t in (table, None))
  np.testing.assert_allclose(with_table, without, atol=1e-5)


def test_sums_share_one_copy_of_the_table():
  """A compiled program holds the table once, however many sums and backward passes of gathers read it: a copy for each
  would take hundreds of MB of GPU memory on fine meshes."""
  num_nodes, num_edges = 1000, 5000
  nodes = np.random.default_rng(0).permutation(np.repeat(np.arange(num_nodes), num_edges // num_nodes))
  table = edge_sums.make_edge_table(nodes, num_nodes)
  assert table is not None

  def loss(x):
    for _ in range(4):
      x = jnp.sin(edge_sums.sum_edges(jnp.sin(edge_sums.gather(x, nodes, table)), nodes, num_nodes, table))
    return x.sum()

  constants = jax.make_jaxpr(jax.grad(loss))(jnp.ones((num_nodes, 1))).consts
  assert sum(np.shape(c) == table[0].shape for c in constants) == 1


@pytest.mark.parametrize("backward", [False, True])
def test_sums_over_the_table_are_in_float32(backward):
  """In bfloat16, 256 + 1 is 256: summed one by one, the small features of a node next to a large one would be lost, in
  the sums and in the backward pass of the gathers."""
  nodes = np.zeros(9, int)
  table = edge_sums.make_edge_table(nodes, 1)
  features = jnp.array([256.0] + [1.0] * 8, jnp.bfloat16)[:, None]
  if backward:
    (total,) = jax.vjp(lambda x: edge_sums.gather(x, nodes, table), jnp.zeros((1, 1), jnp.bfloat16))[1](features)
  else:
    total = edge_sums.sum_edges(features, nodes, 1, table)
  assert total.dtype == jnp.bfloat16
  assert total[0, 0] == 264.0


@pytest.mark.parametrize("empty_first", [False, True])
def test_stacked_tables_with_a_graph_without_edges(empty_first):
  """A part of a graph can have no edges of a kind, as one inside a sea that the coarser mesh leaves out: its sums are 0,
  and those of the other parts do not change."""
  graphs = [np.array([0, 2, 2]), np.array([], int)]
  if empty_first:
    graphs.reverse()
  stacked = edge_sums.stack_edge_tables([edge_sums.make_edge_table(nodes, 5) for nodes in graphs], [*map(len, graphs)])
  assert stacked is not None
  for part, nodes in enumerate(graphs):
    padded = np.concatenate([nodes, np.full(3 - len(nodes), 4)])  # To the last node, as the model pads them.
    features = jnp.asarray(np.arange(1.0, 4.0) * (np.arange(3) < len(nodes)))[:, None]
    sums = edge_sums.sum_edges(features, padded, 5, tuple(block[part] for block in stacked))
    np.testing.assert_array_equal(sums[:, 0], [1, 0, 5, 0, 0] if len(nodes) else np.zeros(5))
