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
"""The layer normalizations of the networks, with a choice of the kernel that computes them.

`xla` is Haiku's layer normalization, compiled by XLA for any device. `transformer_engine` calls the kernels of NVIDIA's
Transformer Engine (https://github.com/NVIDIA/TransformerEngine), an optional library for NVIDIA GPUs: faster and with less
memory, as the backward pass keeps only the mean and variance of each row. The parameters are the same, and the values up
to rounding, so a model trained with one kernel runs with the other. Transformer Engine defines the reverse mode only
(`jax.grad`, `jax.vjp`): `jax.jvp` and second derivatives need `xla`."""

import functools
import logging
from collections.abc import Callable
from typing import Literal

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)

Kernel = Literal["xla", "transformer_engine"]

# Haiku's default, for both kernels.
EPSILON = 1e-5


def _transformer_engine_layer_norm(features: jax.Array, scale: jax.Array, offset: jax.Array) -> jax.Array:
  from transformer_engine.jax.layernorm import layernorm

  return layernorm(features, scale, offset, norm_type="layernorm", zero_centered_gamma=False, epsilon=EPSILON)


@functools.cache  # One warning, however many times the model is built.
def available_kernel(kernel: Kernel) -> Kernel:
  """`kernel`, or `xla` with a warning where Transformer Engine does not run: no GPU, or the library missing, broken or
  without kernels for this GPU, which only a call tells."""
  if kernel == "xla":
    return kernel
  if jax.default_backend() != "gpu":
    reason = f"it needs an NVIDIA GPU, not a {jax.default_backend()}"
  else:
    try:
      with jax.ensure_compile_time_eval():  # A real call, also while the training step is traced.
        ones = jnp.ones((2, 16), jnp.bfloat16)
        jax.block_until_ready(_transformer_engine_layer_norm(ones, ones[0], ones[0]))
      return kernel
    except Exception as error:  # noqa: BLE001 (its checks are assertions, and its libraries fail in their own ways)
      reason = f"it does not run here ({error!r})"
  logger.warning(f"Layer normalizations by XLA instead of Transformer Engine: {reason}")
  return "xla"


class TransformerEngineLayerNorm(hk.Module):
  """`hk.LayerNorm` over the last axis, with the same parameters, computed by Transformer Engine."""

  def __init__(self, create_offset: bool, name: str):
    super().__init__(name=name)
    self._create_offset = create_offset

  def __call__(self, features: jax.Array) -> jax.Array:
    shape, dtype = features.shape[-1:], features.dtype
    scale = hk.get_parameter("scale", shape, dtype, init=jnp.ones)
    offset = jnp.zeros(shape, dtype)
    if self._create_offset:
      offset = hk.get_parameter("offset", shape, dtype, init=jnp.zeros)
    return _transformer_engine_layer_norm(features, scale, offset)


def layer_norm(name: str, kernel: Kernel, create_offset: bool = True) -> Callable[[jax.Array], jax.Array]:
  """The Haiku module `name` that normalizes the last axis, then scales it and, with `create_offset`, adds an offset."""
  if kernel == "transformer_engine":
    return TransformerEngineLayerNorm(create_offset, name=name)
  return hk.LayerNorm(axis=-1, create_scale=True, create_offset=create_offset, eps=EPSILON, name=name)
