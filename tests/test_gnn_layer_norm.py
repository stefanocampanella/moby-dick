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
"""Tests of the choice of the kernel of the layer normalizations, with a stand-in for Transformer Engine, which needs a GPU."""

import dataclasses
import functools
import logging
import sys
import types

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mobydick.gnn import layer_norm as layer_norm_module
from mobydick.gnn.layer_norm import available_kernel, layer_norm
from mobydick.xarray_utils import xarray_jax


@pytest.fixture
def transformer_engine(monkeypatch):
  """A stand-in for the library, with the signature of its `layernorm` and its lack of a forward mode; the calls made."""
  calls = []

  @functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
  def normalize(x, gamma, beta, norm_type, zero_centered_gamma, epsilon):
    assert (norm_type, zero_centered_gamma) == ("layernorm", False)
    wide = x.astype(jnp.float32)
    wide = (wide - wide.mean(-1, keepdims=True)) * jax.lax.rsqrt(wide.var(-1, keepdims=True) + epsilon)
    return (wide * gamma + beta).astype(x.dtype)

  def forward(x, gamma, beta, *settings):
    return jax.vjp(lambda *arrays: normalize.fun(*arrays, *settings), x, gamma, beta)

  normalize.defvjp(forward, lambda *arguments: arguments[-2](arguments[-1]))

  def layernorm(x, gamma, beta, norm_type, zero_centered_gamma=False, epsilon=1e-6, quantizer=None):
    calls.append(x.shape)
    return normalize(x, gamma, beta, norm_type, zero_centered_gamma, epsilon)

  module = types.ModuleType("transformer_engine.jax.layernorm")
  module.layernorm = layernorm  # ty: ignore[unresolved-attribute]
  for name in ("transformer_engine", "transformer_engine.jax"):
    package = types.ModuleType(name)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, name, package)
  sys.modules["transformer_engine"].jax = sys.modules["transformer_engine.jax"]  # ty: ignore[unresolved-attribute]
  monkeypatch.setitem(sys.modules, module.__name__, module)
  return calls


@pytest.fixture(autouse=True)
def forget_the_choice():
  """The choice is made once per process: every test makes its own."""
  available_kernel.cache_clear()
  yield
  available_kernel.cache_clear()


@pytest.mark.parametrize("create_offset", [True, False])
def test_both_kernels_have_the_same_parameters_and_values(transformer_engine, create_offset):
  """A model trained with one kernel runs with the other: same names, shapes and initial values of the parameters, same
  outputs and gradients, with and without an offset."""
  x = jnp.asarray(np.random.default_rng(0).normal(3.0, 2.0, (5, 8)), jnp.float32)
  results = []
  for kernel in ("xla", "transformer_engine"):
    model = hk.transform(lambda x, kernel=kernel: layer_norm("norm", kernel, create_offset)(x))
    params = model.init(jax.random.key(0), x)
    loss = lambda params, x, model=model: (model.apply(params, None, x) ** 3).sum()
    results.append((params, model.apply(params, None, x), jax.grad(loss, argnums=(0, 1))(params, x)))
  assert len(transformer_engine) == 3  # Initialization, values and gradients of the second kernel only.
  jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4), *results)


@pytest.mark.parametrize("decoder", ["gnn", "interpolation"])
def test_the_whole_model_uses_the_kernel(tiny_model, transformer_engine, decoder):
  """The setting reaches every layer normalization of the model, embedders and decoders included: as many calls as there are
  normalizations in the parameters, and the predictions of the other kernel."""

  settings = tiny_model.settings.model_copy(update={"decoder": decoder})
  tiny_model = dataclasses.replace(tiny_model, settings=settings)

  def predict(kernel):
    model = hk.transform(lambda *batch: tiny_model.leviathan(_layer_norm_kernel=kernel)(*batch))
    params = model.init(jax.random.key(0), *tiny_model.batch)
    transformer_engine.clear()
    return params, xarray_jax.unwrap_data(model.apply(params, None, *tiny_model.batch)["zos"])

  params, expected = predict("xla")
  assert not transformer_engine
  other_params, predictions = predict("transformer_engine")
  assert len(transformer_engine) == sum(name.endswith("layer_norm") for name in params)
  jax.tree.map(np.testing.assert_array_equal, other_params, params)
  np.testing.assert_allclose(predictions, expected, rtol=1e-3, atol=1e-3)


def test_without_a_gpu_xla_takes_over_with_one_warning(caplog):
  """The same settings file works on a machine without a GPU; the log says once that another kernel runs."""
  with caplog.at_level(logging.WARNING, layer_norm_module.__name__):
    assert [available_kernel("transformer_engine") for _ in range(2)] == ["xla", "xla"]
  (record,) = caplog.records
  assert "needs an NVIDIA GPU, not a cpu" in record.message


@pytest.mark.parametrize("error", [ImportError, OSError, AssertionError])
def test_a_library_that_does_not_load_is_replaced_by_xla(monkeypatch, caplog, error):
  """On a GPU, a missing library, one whose native part does not load there or one whose own
  checks fail (they are assertions) must not stop a training."""

  class Broken:
    def find_spec(self, name, path=None, target=None):
      if name.startswith("transformer_engine"):
        raise error("libtransformer_engine.so")

  monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
  monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
  with caplog.at_level(logging.WARNING, layer_norm_module.__name__):
    assert available_kernel("transformer_engine") == "xla"
  assert "libtransformer_engine.so" in caplog.text


def test_a_library_without_kernels_for_the_gpu_is_replaced_by_xla(monkeypatch, transformer_engine, caplog):
  """A library made for other GPUs loads, and fails when it is called: the choice calls it once before relying on it."""

  def fail(*arguments, **settings):
    raise RuntimeError("no kernel image is available for execution on the device")

  monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
  monkeypatch.setattr(sys.modules["transformer_engine.jax.layernorm"], "layernorm", fail)
  with caplog.at_level(logging.WARNING, layer_norm_module.__name__):
    assert available_kernel("transformer_engine") == "xla"
  assert "no kernel image" in caplog.text


def test_the_choice_works_while_a_function_is_traced(monkeypatch, transformer_engine):
  """The model is built inside jitted and mapped functions: the trial call must run there, not become part of them."""
  monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
  chosen = []

  def build(x):
    chosen.append(available_kernel("transformer_engine"))
    return x

  assert not jax.make_jaxpr(build)(1.0).jaxpr.eqns
  assert chosen == ["transformer_engine"]


def test_with_a_gpu_and_the_library_the_kernel_is_used(monkeypatch, transformer_engine, caplog):
  """Nothing is replaced where Transformer Engine can run, and xla stays xla."""
  monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
  assert available_kernel("transformer_engine") == "transformer_engine"
  assert available_kernel("xla") == "xla"
  assert not caplog.records
