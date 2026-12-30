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
"""Gathers from the nodes to the edges of a graph and sums from the edges to the nodes, each the backward pass of the other.

A sum is usually a scatter, in which the threads of a GPU add to the same nodes with atomic operations. Unless a few nodes
have far more edges than the others, reading the edges of each node from a table is several times faster.

JAX cannot batch these operations over a table: `jax.vmap` and what uses it (`jax.jacrev`, `jax.jacfwd`, `jax.hessian`) need
graphs made with `MAX_ENTRIES_PER_EDGE = 0`, which have no tables. `jax.grad`, `jax.vjp` and `jax.jvp` work."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import linear_call

# A table is made with at most this many entries per edge: a few nodes with many edges would make it large.
MAX_ENTRIES_PER_EDGE = 16

# The columns of each block of a table, summed at once: XLA has other code for sums of 32 or more values on GPUs, many
# times slower here (`IsUnnestedReductionFasterThanElemental` in its reduction_utils.cc).
COLUMNS_PER_BLOCK = 16

# A table [num_nodes, largest number of edges of a node], in blocks of columns.
EdgeTable = tuple[np.ndarray, ...]


def make_edge_table(nodes: np.ndarray, num_nodes: int) -> EdgeTable | None:
  """The table of the edges of each node, given the node of each edge; the rows of nodes with fewer edges end with the
  number of edges, which is no edge. None if the table would be too large."""
  num_edges = len(nodes)
  counts = np.bincount(nodes, minlength=num_nodes)
  if num_nodes * counts.max(initial=0) > MAX_ENTRIES_PER_EDGE * num_edges:
    return None
  edges = np.argsort(nodes, kind="stable")
  first = np.cumsum(counts) - counts
  table = np.full((num_nodes, counts.max(initial=0)), num_edges, np.int32)
  table[nodes[edges], np.arange(num_edges) - first[nodes[edges]]] = edges
  # Cut here once: programs hold one copy of each array, however many sums read it, but one of every new slice.
  return tuple(table[:, start : start + COLUMNS_PER_BLOCK] for start in range(0, table.shape[1], COLUMNS_PER_BLOCK))


def gather(features: jax.Array, nodes: jax.Array | np.ndarray, table: EdgeTable | None) -> jax.Array:
  """The features [num_edges, ...] of the node of each edge, from those of the nodes [num_nodes, ...]. With a table, the
  backward pass sums over it."""
  if table is None:
    return features[nodes]
  return linear_call(lambda _, x: x[nodes], lambda _, x: _sum_over_table(x, table), (), features)


def sum_edges(features: jax.Array, nodes: jax.Array | np.ndarray, num_nodes: int, table: EdgeTable | None) -> jax.Array:
  """The sum [num_nodes, ...] over the edges of each node of their features [num_edges, ...]."""
  if table is None:
    return jax.ops.segment_sum(features, nodes, num_nodes)
  return linear_call(lambda _, x: _sum_over_table(x, table), lambda _, x: x[nodes], (), features)


def _sum_over_table(features: jax.Array, table: EdgeTable) -> jax.Array:
  # Summed in float32: bfloat16 loses the small terms.
  dtype = jnp.promote_types(features.dtype, jnp.float32)
  total = sum(jnp.take(features, block, axis=0, mode="fill", fill_value=0).sum(axis=1, dtype=dtype) for block in table)
  return jnp.asarray(total).astype(features.dtype)
