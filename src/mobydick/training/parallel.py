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

from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from mobydick.data.pipeline import InputsTargetsForcingsIterator
from mobydick.data.source import InputsTargetsForcings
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
