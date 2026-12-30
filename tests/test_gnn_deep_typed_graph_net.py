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
"""Tests of the configurable graph network (deep_typed_graph_net.py) on a small hand-made graph."""

import itertools
import re
from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend.core import subjaxprs

from mobydick.gnn import deep_typed_graph_net, typed_graph
from mobydick.training.config import PolicyConfig
from mobydick.training.predictor import get_policy

NUM_NODES = 4
SENDERS, RECEIVERS = np.array([0, 1, 2, 3, 0]), np.array([1, 2, 3, 0, 2])


def _graph(context=None) -> typed_graph.TypedGraph:
  rng = np.random.default_rng(0)
  return typed_graph.TypedGraph(
    context=typed_graph.Context(n_graph=np.array([1]), features=() if context is None else context),
    nodes={"n": typed_graph.NodeSet(n_node=np.array([NUM_NODES]), features=rng.normal(size=(NUM_NODES, 3)))},
    edges={
      typed_graph.EdgeSetKey("e", ("n", "n")): typed_graph.EdgeSet(
        n_edge=np.array([len(SENDERS)]),
        indices=typed_graph.EdgesIndices(senders=SENDERS, receivers=RECEIVERS),
        features=rng.normal(size=(len(SENDERS), 2)),
      )
    },
  )


def _network(**options):
  settings = {
    "node_latent_size": {"n": 8},
    "edge_latent_size": {"e": 8},
    "mlp_hidden_size": 8,
    "mlp_num_hidden_layers": 1,
    "num_message_passing_steps": 2,
    "node_output_size": {"n": 5},
    "remat": False,
    **options,
  }
  return deep_typed_graph_net.DeepTypedGraphNet(**settings)


def _run(graph=None, **options):
  transformed = hk.transform(lambda g: _network(**options)(g))
  graph = _graph() if graph is None else graph
  params = transformed.init(jax.random.key(0), graph)
  return transformed.apply(params, None, graph), params


@pytest.mark.parametrize(
  "options",
  [
    {},
    {"use_concat_trick": False},
    {"use_layer_norm": False},
    {"include_sent_messages_in_node_update": True},
    {"activation": "swish"},
    {"activation": "identity"},
    {"activation": "tanh"},
    {"aggregate_edges_for_nodes_fn": "segment_mean"},
    {"aggregate_normalization": 2.0},
    {"embed_edges": False, "edge_latent_size": {"e": 2}},
    {"num_processor_repetitions": 2},
    {"scan": True},
    {"edge_output_size": {"e": 3}},
  ],
  ids=lambda options: "-".join(f"{k}={v}" for k, v in options.items()) or "defaults",
)
def test_options(options):
  """Every option builds a network whose outputs have the requested sizes and are finite."""
  output, _ = _run(**options)
  nodes = output.nodes["n"].features
  assert nodes.shape == (NUM_NODES, 5) and np.isfinite(nodes).all()
  if "edge_output_size" in options:
    assert output.edges[typed_graph.EdgeSetKey("e", ("n", "n"))].features.shape == (len(SENDERS), 3)


@pytest.mark.parametrize("hidden_layers", [0, 1, 2])
def test_the_concat_trick_has_the_layers_of_the_mlp(hidden_layers):
  """With the concat trick (a first layer per argument, summed) the MLPs have as many layers, of the same sizes, as
  without it. The first layer had the output size instead of the hidden size, which narrowed the output network (512 ->
  197 -> 197 in Leviathan), and no hidden layers still gave two layers."""

  def output_layers(use_concat_trick):
    _, params = _run(use_concat_trick=use_concat_trick, mlp_num_hidden_layers=hidden_layers, mlp_hidden_size=6)
    # The output network has one argument, so its first layer is not split; the names sort in the order of the layers.
    return [p["w"].shape for name, p in sorted(params.items()) if "decoder_nodes_n" in name and "w" in p]

  sizes = [8] + [6] * hidden_layers + [5]
  assert output_layers(True) == output_layers(False) == list(itertools.pairwise(sizes))


def test_repetitions_reuse_the_processor():
  """Repeating the processor adds no parameters."""
  _, once = _run()
  _, twice = _run(num_processor_repetitions=2)
  assert jax.tree.structure(once) == jax.tree.structure(twice)


def test_context_features_are_given_to_every_node():
  """Graph-level (context) features are concatenated to each node's features before the embedding."""
  _, params = _run(_graph(context=np.ones((1, 4))), use_concat_trick=False)
  _, without = _run(use_concat_trick=False)
  embedder = next(name for name in params if "encoder_nodes_n" in name and name.endswith("linear_0"))
  assert params[embedder]["w"].shape[0] == without[embedder]["w"].shape[0] + 4


@pytest.mark.parametrize(
  ("options", "message"),
  [
    ({"activation": "no_such_function"}, "Unknown activation"),
    ({"aggregate_edges_for_nodes_fn": "no_such_function"}, "Unknown aggregate"),
  ],
)
def test_invalid_names(options, message):
  """Activations and aggregations are looked up by name: unknown names are errors."""
  with pytest.raises(ValueError, match=message):
    hk.transform(lambda: _network(**options)).init(None)


def test_aggregate_normalization_requires_a_sum():
  """Normalizing the aggregated messages only makes sense for sums."""
  with pytest.raises(AssertionError):
    hk.transform(lambda: _network(aggregate_edges_for_nodes_fn="segment_mean", aggregate_normalization=2.0)).init(None)


def _loss(params, **options):
  """A scalar of the outputs of a scanned processor of 3 steps, to differentiate."""
  settings = {"num_message_passing_steps": 3, "scan": True, "remat": True, "prevent_cse": False, **options}
  output = hk.transform(lambda g: _network(**settings)(g)).apply(params, None, _graph())
  return (output.nodes["n"].features ** 2).sum()


@pytest.mark.parametrize("offload", [False, True])
def test_offloading_keeps_the_step_inputs_on_the_host(offload):
  """The scan of the forward pass stacks the node and edge features that enter each step, for the backward pass: with the
  offload policy each is sent to the host inside the loop, so that the stack is never on the device. Naming the outputs
  of the steps, as before, moved nothing."""
  policy = get_policy(PolicyConfig(offload_step_inputs=offload))
  _, params = _run(num_message_passing_steps=3)
  jaxpr = jax.make_jaxpr(jax.grad(lambda p: _loss(p, policy=policy)))(params)
  forward = next(e for e in jaxpr.eqns if e.primitive.name == "scan" and not e.params["reverse"])
  body = forward.params["jaxpr"].jaxpr
  puts = [e for e in body.eqns if e.primitive.name == "device_put" and "Host" in str(e.params["devices"])]
  on_host = {variable for equation in puts for variable in equation.outvars}
  stacked = {
    inner.aval.shape: inner in on_host
    for outer, inner in zip(forward.outvars, body.outvars, strict=True)
    if outer.aval.shape == (3, *inner.aval.shape)  # ty: ignore[unresolved-attribute]  # arrays, so with a shape
  }
  assert stacked[(NUM_NODES, 8)] == stacked[(len(SENDERS), 8)] == offload
  assert not any(host for shape, host in stacked.items() if shape not in {(NUM_NODES, 8), (len(SENDERS), 8)})

  expected = jax.value_and_grad(_loss)(params)
  actual = jax.jit(jax.value_and_grad(lambda p: _loss(p, policy=policy)))(params)
  jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5), actual, expected)


def _stacked_bytes(params, policy: PolicyConfig, memory: str) -> int:
  """The bytes per step that the forward scan of a processor of 3 steps stacks for the backward pass, in this memory."""
  options = {"policy": get_policy(policy), "compress_step_inputs": policy.compress_step_inputs}
  jaxpr = jax.make_jaxpr(jax.grad(lambda p: _loss(p, **options)))(params)
  forward = next(e for e in jaxpr.eqns if e.primitive.name == "scan" and not e.params["reverse"])
  stacked: list[Any] = [v.aval for v in forward.outvars]
  return (
    sum(a.size * a.dtype.itemsize for a in stacked if a.shape[:1] == (3,) and memory in str(a.memory_space).lower())
    // 3
  )


@pytest.mark.parametrize("offload", [False, True])
def test_compressed_step_inputs_take_a_byte_per_value(offload):
  """With compression the scan keeps the node and edge features that enter each step in 8 bits, plus one scale per row,
  and no exact copy of them: the custom gradient must not keep its arguments. Offloading moves them to the host."""
  _, params = _run(num_message_passing_steps=3)
  settings = PolicyConfig(compress_step_inputs=True, offload_step_inputs=offload)
  rows, scale_bytes = NUM_NODES + len(SENDERS), 4
  assert _stacked_bytes(params, settings, "host" if offload else "device") == rows * (8 + scale_bytes)


@pytest.mark.parametrize("options", [{}, {"scan": False}, {"num_message_passing_steps": 1}, {"edge_chunk_size": 2}])
def test_compression_changes_only_the_gradients_and_only_slightly(options):
  """The forward pass uses the exact step inputs, the backward pass their copies in 8 bits: the loss is the same and the
  gradient within 2 %, but not the same."""
  _, params = _run(num_message_passing_steps=options.get("num_message_passing_steps", 3))
  policy = get_policy(PolicyConfig(compress_step_inputs=True))
  exact, compressed = (
    jax.jit(jax.value_and_grad(lambda p, extra=extra: _loss(p, **options, **extra)))(params)
    for extra in ({}, {"compress_step_inputs": True, "policy": policy})
  )
  np.testing.assert_allclose(compressed[0], exact[0], rtol=1e-6)
  a, b = (np.concatenate([np.ravel(x) for x in jax.tree.leaves(gradient)]) for _, gradient in (exact, compressed))
  assert 0 < np.linalg.norm(a - b) < 0.02 * np.linalg.norm(a)


@pytest.mark.parametrize("scan", [False, True])
def test_prevent_cse_applies_to_compressed_steps(scan):
  """Outside a loop, prevent_cse ties the recomputation of a compressed step to its cotangents, as that of the others:
  without the barrier XLA ran it early and held the activations, 7 GiB in a large model. A scan does not need it."""
  _, params = _run(num_message_passing_steps=3)
  options = {"scan": scan, "compress_step_inputs": True, "policy": get_policy(PolicyConfig(compress_step_inputs=True))}

  def barriers(prevent_cse: bool) -> int:
    gradient = jax.grad(lambda p: _loss(p, prevent_cse=prevent_cse, **options))
    return jax.jit(gradient).lower(params).as_text().count("optimization_barrier")

  # The embedders and the output network have one each; unrolled, each of the 3 steps has another.
  assert barriers(True) - barriers(False) == (2 if scan else 5)


def test_compression_rounds_to_8_bits_of_each_row():
  """A row comes back within half a step of 1 / 127 of its largest magnitude, in its own type, and a row of zeros exactly."""
  x = jnp.array([[1.0, -4.0, 0.3], [0.0, 0.0, 0.0], [1e-20, 3e-21, 0.0]], jnp.bfloat16)
  y = deep_typed_graph_net._decompress(deep_typed_graph_net._compress(x))
  assert y.dtype == x.dtype
  tolerance = np.abs(np.asarray(x, np.float32)).max(-1, keepdims=True) * (0.5 / 127 + 2**-8)
  assert (np.abs(np.asarray(y, np.float32) - np.asarray(x, np.float32)) <= tolerance).all()


@pytest.mark.parametrize("edge_chunk_size", [0, 2])
def test_a_step_equals_the_one_written_out_here(edge_chunk_size):
  """A step adds LN(MLP(LN(x))) to its edges and nodes, whose MLP also gets the normalized sum of the messages. Values and
  gradients are those of the step written out here with the same parameters, which gathers the nodes on the edges before
  the first layer of the edge MLP: the network applies that layer to the nodes first, once per node."""
  graph = _graph()
  (key,) = graph.edges
  nodes, edges = graph.nodes["n"].features, graph.edges[key].features
  options = {
    "embed_nodes": False,
    "embed_edges": False,
    "node_latent_size": {"n": 3},
    "edge_latent_size": {"e": 2},
    "num_message_passing_steps": 1,
    "node_output_size": None,
    "activation": "swish",
  }
  _, params = _run(**options)

  def network(params):
    chunked = hk.transform(lambda g: _network(edge_chunk_size=edge_chunk_size, **options)(g))
    updated = chunked.apply(params, None, graph)
    return updated.edges[key].features, updated.nodes["n"].features

  def written_out(params):
    def get(name):
      (found,) = [p for full, p in params.items() if full.endswith(f"processor_{name}")]
      return found

    def norm(name, x):
      p = get(name)
      return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5) * p["scale"] + p["offset"]

    def mlp(name, *args):
      layers = [get(f"{name}_linear_concat_trick_arg_{n}") for n in range(len(args))]
      x = jax.nn.swish(sum(arg @ layer["w"] + layer["b"] for arg, layer in zip(args, layers, strict=True)))
      last = get(f"{name}_mlp/~/linear_0")
      return norm(f"{name}_layer_norm", x @ last["w"] + last["b"])

    e, n = norm("edges_e_input_layer_norm", edges), norm("nodes_n_input_layer_norm", nodes)
    messages = mlp("edges_e", e, n[SENDERS], n[RECEIVERS])
    summed = norm("nodes_n_messages_0_input_layer_norm", jnp.zeros((NUM_NODES, 2)).at[RECEIVERS].add(messages))
    return edges + messages, nodes + mlp("nodes_n", n, summed)

  def loss(params, f):
    return sum((x**3).sum() for x in f(params))

  results = [(f(params), jax.grad(loss)(params, f)) for f in (network, written_out)]
  jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-3, atol=2e-4), *results)


def test_the_edges_are_normalized_in_chunks():
  """With edge chunks no array of the edge update has a row for every edge but its input and its output: normalizing all
  edges first kept a copy of their states, several GiB on fine meshes, which the chunks are there to save."""
  options = {
    "embed_nodes": False,
    "embed_edges": False,
    "node_latent_size": {"n": 3},
    "edge_latent_size": {"e": 2},
    "num_message_passing_steps": 1,
    "node_output_size": None,
  }
  graph = _graph()
  _, params = _run(graph, **options)

  def square_roots(edge_chunk_size: int) -> set[int]:  # The rows of the normalizations.
    network = hk.transform(lambda g: _network(edge_chunk_size=edge_chunk_size, **options)(g))

    def rows(jaxpr):
      here = {e.outvars[0].aval.shape[0] for e in jaxpr.eqns if e.primitive.name in ("rsqrt", "sqrt")}
      return here.union(*(rows(inner) for inner in subjaxprs(jaxpr)))

    return rows(jax.make_jaxpr(lambda p: network.apply(p, None, graph).nodes["n"].features)(params).jaxpr)

  # Initialized with chunks, the network has the same parameters as without.
  _, chunked_params = _run(graph, edge_chunk_size=2, **options)
  jax.tree.map(np.testing.assert_array_equal, chunked_params, params)
  assert square_roots(0) == {len(SENDERS), NUM_NODES}
  assert square_roots(2) == {2, NUM_NODES}


def test_the_output_network_is_the_mlp_alone():
  """The output MLP gets the state as it is, and nothing follows it, as in GraphCast: a layer normalization there was never
  tested. Without steps the output is that MLP, with no other parameters."""
  options = {"embed_nodes": False, "embed_edges": False, "num_message_passing_steps": 0, "activation": "swish"}
  graph = _graph()
  output, params = _run(graph, **options)
  first, last = (params[name] for name in sorted(params))
  hidden = jax.nn.swish(graph.nodes["n"].features @ first["w"] + first["b"])
  np.testing.assert_allclose(output.nodes["n"].features, hidden @ last["w"] + last["b"], rtol=1e-4, atol=1e-5)


def test_a_node_set_without_latent_size_passes_as_it_is():
  """A step that updates only the receivers leaves the features of the senders as they were: the residual connection added
  them to themselves, doubling them."""
  rng = np.random.default_rng(0)
  nodes = {n: typed_graph.NodeSet(n_node=np.array([4]), features=rng.normal(size=(4, 8))) for n in ("s", "r")}
  edges = typed_graph.EdgeSet(
    n_edge=np.array([4]), indices=typed_graph.EdgesIndices(np.arange(4), np.arange(4)), features=rng.normal(size=(4, 8))
  )
  graph = _graph()._replace(nodes=nodes, edges={typed_graph.EdgeSetKey("e", ("s", "r")): edges})
  options = {"embed_nodes": False, "embed_edges": False, "node_output_size": None, "num_message_passing_steps": 1}
  output, _ = _run(graph, node_latent_size={"r": 8}, **options)
  np.testing.assert_array_equal(output.nodes["s"].features, nodes["s"].features)
  assert not np.allclose(output.nodes["r"].features, nodes["r"].features)


def test_a_scan_of_one_step_keeps_the_recomputation():
  """XLA inlines a loop of one step, and would then merge its recomputation with the forward pass: prevent_cse, left out of
  longer scans, applies to it, so that the compiled gradient has the matrix products of the unrolled step."""
  _, params = _run(num_message_passing_steps=1)

  def matrix_products(scan: bool) -> int:
    gradient = jax.grad(lambda p: _loss(p, num_message_passing_steps=1, scan=scan, prevent_cse=True))
    return len(re.findall(r" dot\(", str(jax.jit(gradient).lower(params).compile().as_text())))

  assert matrix_products(scan=True) == matrix_products(scan=False)
