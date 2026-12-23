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
"""Write datasets to local Zarr v3 stores with TensorStore: one chunk per timestep and depth level, sharded along time."""

import logging
import pathlib
import shutil
import time
from collections.abc import Hashable
from typing import Protocol

import dask
import dask.array
import humanize
import numcodecs
import tensorstore
import xarray as xr
from dask.diagnostics import ProgressBar
from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec

from mobydick.data.config import CompressorConfig
from mobydick.data.source import get_tensorstore_context

logger = logging.getLogger(__name__)

# Dimensions with one chunk per index; arrays are whole along the others.
_CHUNKED_DIMS = ("time", "depth")


class Layout(Protocol):
  """The settings of a store's layout and of its writer (those of mobydick.data.config that write one)."""

  time_shard: int
  depth_time_shard: int
  compressor: CompressorConfig
  num_workers: int
  io_threads: int


def write_chunks(variable: xr.Variable, configs: Layout) -> dict[str, int]:
  """Timesteps per Dask chunk: a v3 shard, also used for v2 to keep the graph small. Other dimensions are whole."""
  if "time" not in variable.dims:
    return {}
  return {"time": configs.depth_time_shard if "depth" in variable.dims else configs.time_shard}


def compressor(blosc: CompressorConfig, zarr_format: int) -> numcodecs.Blosc | BloscCodec:
  if zarr_format == 2:
    shuffle = {
      "noshuffle": numcodecs.Blosc.NOSHUFFLE,
      "shuffle": numcodecs.Blosc.SHUFFLE,
      "bitshuffle": numcodecs.Blosc.BITSHUFFLE,
    }[blosc.shuffle]
    return numcodecs.Blosc(cname=blosc.cname, clevel=blosc.clevel, shuffle=shuffle)
  return BloscCodec(cname=blosc.cname, clevel=blosc.clevel, shuffle=blosc.shuffle)


def get_encoding(dataset: xr.Dataset, configs: Layout) -> dict[Hashable, dict]:
  """One chunk per timestep and depth level, sharded along time (Zarr v3); static and coordinate arrays whole."""
  codec = compressor(configs.compressor, 3)
  encoding = {}
  for name, variable in dataset.variables.items():
    if name in dataset.coords or "time" not in variable.dims:
      encoding[name] = {"chunks": variable.shape, "compressors": codec}
      continue
    # Shards are the Dask chunks (write_chunks). The sharding codec is explicit, with the chunks it holds.
    encoding[name] = {
      "chunks": variable.data.chunksize,
      "serializer": ShardingCodec(
        chunk_shape=tuple(1 if dim in _CHUNKED_DIMS else size for dim, size in variable.sizes.items()),
        codecs=[BytesCodec(), codec],
      ),
      "compressors": None,
    }
  return encoding


def write(
  dataset: xr.Dataset,
  output_path: pathlib.Path,
  configs: Layout,
  context: tensorstore.Context,
  overwrite: bool = False,
):
  """Write to a local Zarr store: metadata and coordinates with xarray, data variables with TensorStore."""
  # Without computing, to_zarr writes metadata and in-memory (coordinate) arrays only.
  dataset.to_zarr(
    output_path,
    mode="w" if overwrite else "w-",
    compute=False,
    encoding=get_encoding(dataset, configs),
    zarr_format=3,
    consolidated=True,
  )
  names = list(dataset.data_vars)
  targets = [
    tensorstore.open(
      {
        "driver": "zarr3",
        "kvstore": {"driver": "file", "path": str(output_path / str(name))},
      },
      context=context,
      open=True,
      write=True,
    )
    for name in names
  ]
  dask.array.store(
    # Scalars have no chunks, and are not Dask arrays.
    [dask.array.asarray(dataset[name].data) for name in names],
    [target.result() for target in targets],
    lock=False,
  )


def write_store(dataset: xr.Dataset, output_path: pathlib.Path, configs: Layout, overwrite: bool = False) -> None:
  """`write`, with the threads of the settings, a progress bar and the time taken in the log.

  The store is written beside output_path, with `.partial` added to its name, and renamed when complete: one whose
  writing was interrupted opens like a complete one, with missing values where nothing was written. With overwrite, the
  store replaced is deleted first (there may be no room for two). Without it, an unfinished store is an error too:
  another run may be writing it.
  """
  partial = output_path.with_name(output_path.name + ".partial")
  if output_path.exists() and not overwrite:
    raise FileExistsError(f"{output_path} exists")
  if partial.exists() and not overwrite:
    raise FileExistsError(
      f"{partial} exists: another run is writing it, or was interrupted (then delete it, or pass --overwrite)"
    )
  for path in (partial, output_path):
    if path.exists():
      shutil.rmtree(path)
  logger.info(f"Writing {humanize.naturalsize(dataset.nbytes)} (uncompressed) to {output_path}")
  start_time = time.perf_counter()
  context = get_tensorstore_context(configs.io_threads)
  with dask.config.set(scheduler="threads", num_workers=configs.num_workers), ProgressBar(dt=5):
    write(dataset, partial, configs, context)
  partial.rename(output_path)
  logger.info(f"Done in {humanize.precisedelta(time.perf_counter() - start_time)}")
