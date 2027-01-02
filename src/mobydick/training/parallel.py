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
"""Data parallelism: the device mesh, batches on the devices and the data-parallel loss and gradients."""

from collections.abc import Callable
from typing import Any

import jax
from jax.experimental import mesh_utils
from jax.sharding import AxisType, Mesh
from jax.sharding import PartitionSpec as P

from mobydick.data.pipeline import InputsTargetsForcingsIterator
from mobydick.data.source import InputsTargetsForcings
from mobydick.graphs.partition import SPACE_AXIS
from mobydick.xarray_utils import xarray_jax


def next_batch_on_device(
  iterator: InputsTargetsForcingsIterator,
  device_mesh: Mesh,
  mp_prefetch: bool = False,
) -> InputsTargetsForcings:
  batch_on_host = next(iterator)
  batch = xarray_jax.make_array_from_process_local_data(batch_on_host, mesh=device_mesh, spec=P("batch"))
  if mp_prefetch:
    # Release this process's references to Grain's shared-memory arrays now, rather than at the next batch. No wait for
    # the transfer is needed: the device arrays keep the host arrays alive until it completes.
    del batch_on_host
  return batch


def _make_hybrid_mesh(
  axis_names: tuple[str, ...],
  local_shape: tuple[int, ...],
  process_shape: tuple[int, ...],
) -> Mesh:
  # `jax.make_mesh` rejects meshes spanning several GPU nodes, which JAX treats as separate slices. Lay out each
  # process's devices by local_shape and the processes by process_shape instead, so that axis i has size
  # local_shape[i] * process_shape[i].
  devices = mesh_utils.create_hybrid_device_mesh(local_shape, process_shape, process_is_granule=True)
  return Mesh(devices, axis_names, axis_types=(AxisType.Explicit,) * len(axis_names))


def make_batch_mesh() -> Mesh:
  """A one-dimensional mesh over all devices, with axis "batch"."""
  return _make_hybrid_mesh(("batch",), (jax.local_device_count(),), (jax.process_count(),))


def make_device_mesh(devices_per_window: int = 1) -> Mesh:
  """The mesh over all devices along which the batch is split, with a second axis, over which the windows are not, if groups
  of several devices share them. The groups are of consecutive devices, those of a process and of the next ones, as
  `mobydick.data.pipeline.process_group` has it for the windows that each process reads."""
  batch_mesh = make_batch_mesh()
  if devices_per_window == 1:
    return batch_mesh
  if batch_mesh.devices.size % devices_per_window:
    raise ValueError(f"{batch_mesh.devices.size} devices cannot be split in groups of {devices_per_window}")
  devices = batch_mesh.devices.reshape(-1, devices_per_window)
  return Mesh(devices, ("batch", SPACE_AXIS), axis_types=(AxisType.Explicit,) * 2)


# Per-device rng keys in data parallelism. The model is deterministic today, but a probabilistic variant will need a
# key in the predictor and the loss, different on every device (each holds different samples of the batch). The
# fold-in trick of the UvA tutorial [1], `fold_in(key, axis_index("batch"))`, works in shard_map on our mesh with
# Explicit axes only if the key is an argument of shard_map (spec P(), the same key on every device, folded inside).
# Closing over a key computed outside shard_map fails with
#
#   NotImplementedError: Closing over inputs to shard_map where the input is sharded on `Explicit` axes is not
#   implemented. As a workaround, please pass those inputs as an argument to shard_map.
#   Got input with shape key<fry>[]({Explicit: ('batch',)})
#
# (the error that kept the previous helper from passing keys, see [4]). Splitting the key into one per device and
# sharding it along the batch axis also works, once resharded explicitly
# (`jax.reshard(jax.random.split(key, n), P("batch"))`); without it, shard_map rejects the unsharded keys. On rng keys
# and sharding, see also [2] and [3].
#
# [1] https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/scaling/JAX/data_parallel_fsdp.html
# [2] https://github.com/jax-ml/jax/discussions/22862
# [3] https://github.com/jax-ml/jax/issues/22860
# [4] https://github.com/jax-ml/jax/issues/29162
def data_parallel(
  fn: Callable[..., Any], mesh: Mesh, batch_axis: str = "batch", check_vma: bool = False
) -> Callable[..., Any]:
  """Maps `fn(params, rng, data, static_data)` over the shards of `data` along the `batch_axis` of `mesh`.

  `params`, `rng` and `static_data` are passed whole to every device; each device folds its index along the batch
  axis into `rng`, so the devices get different keys. Results are concatenated along their leading axis.
  """

  def local_fn(params, rng, data, static_data):
    return fn(params, jax.random.fold_in(rng, jax.lax.axis_index(batch_axis)), data, static_data)

  return jax.shard_map(
    local_fn, mesh=mesh, in_specs=(P(), P(), P(batch_axis), None), out_specs=P(batch_axis), check_vma=check_vma
  )
