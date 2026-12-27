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
"""The local copy of the dataset (moby-dick download): its variables as published, in one Zarr v3 store.

Everything moby-dick needs (the mask, the statistics, the training store) is computed from this copy, which TensorStore
reads, unlike the Icechunk repository it comes from. The snapshot copied is in its attributes.
"""

import pathlib

import numpy as np
import xarray as xr
import zarr

from mobydick.data import icechunk_store, zarr_store
from mobydick.data.config import DownloadConfig


def select(dataset: xr.Dataset, configs: DownloadConfig) -> xr.Dataset:
  """The variables and days to copy, lazily, one Dask chunk per shard; every coordinate is kept (bounds included)."""
  if configs.variables is not None:
    if unknown := sorted(set(configs.variables) - set(dataset.data_vars)):
      raise ValueError(f"Variables not in the dataset: {unknown}")
    # Coordinates of dimensions no selected variable has (the bounds' bnds) would be dropped.
    dataset = dataset[configs.variables].assign_coords(dataset.coords)
  if configs.period is not None:
    start, end = (np.datetime64(day, "D") for day in configs.period)
    dataset = dataset.sel(time=slice(start, end + np.timedelta64(1, "D") - np.timedelta64(1, "ns")))
    if dataset.sizes["time"] == 0:
      raise ValueError(f"No timesteps in the period {configs.period[0]} to {configs.period[1]}")
  chunked = {name: values.chunk(zarr_store.write_chunks(values.variable, configs)) for name, values in dataset.items()}
  # The encoding of the source (its chunks and codecs) does not apply to the copy.
  return dataset.assign(chunked).drop_encoding()


def write_local_copy(
  dataset_path: str, output_path: pathlib.Path, configs: DownloadConfig, overwrite: bool = False, ref: str = "main"
) -> None:
  """Copy the dataset repository at dataset_path, at a branch, tag or snapshot, to output_path."""
  session = icechunk_store.read_session(dataset_path, ref, configs.s3_region)
  with zarr.config.set({"async.concurrency": configs.io_threads}):
    dataset = select(icechunk_store.open_input(session), configs)
    dataset.attrs.update(icechunk_store.provenance(dataset=(dataset_path, session)))
    dataset.attrs["settings"] = configs.model_dump_json()
    zarr_store.write_store(dataset, output_path, configs, overwrite)
