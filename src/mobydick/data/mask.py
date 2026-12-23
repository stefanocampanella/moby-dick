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
"""The boolean mask of the grid (moby-dick compute-mask), from the local copy of the dataset."""

import logging
import pathlib

import xarray as xr

from mobydick.data.config import MaskConfig
from mobydick.data.source import open_store

logger = logging.getLogger(__name__)


def as_bool(mask: xr.DataArray) -> xr.DataArray:
  """A mask as booleans, read into memory: True where positive (a sea fraction above 0, an integer mask of 1), False
  elsewhere and where missing (NaN)."""
  return (mask.compute() > 0).drop_encoding()


def get_mask(dataset: xr.Dataset, configs: MaskConfig) -> xr.DataArray:
  """Return the mask variable of the dataset at one depth level, as a boolean array without depth (read)."""
  if configs.name not in dataset:
    raise ValueError(f"Mask {configs.name!r} not in the dataset")
  mask = dataset[configs.name]
  if "time" in mask.dims:
    raise ValueError(f"Mask {configs.name!r} depends on time: expected a static variable")
  if "depth" in mask.dims:
    mask = mask.isel(depth=configs.level, drop=True)
  elif configs.level != 0:
    raise ValueError(f"Mask {configs.name!r} has no depth dimension: level must be 0")
  # The source encoding (e.g. an integer dtype and fill value) does not apply to booleans.
  mask = as_bool(mask)
  if not mask.any():
    raise ValueError(f"Mask {configs.name!r} is positive nowhere at level {configs.level}")
  mask.attrs["history"] = (
    f"{mask.attrs.get('history', '')}\n{configs.name} at depth position {configs.level}, as booleans (moby-dick "
    "compute-mask)."
  ).strip()
  return mask


def write_mask_store(
  dataset_path: str, output_path: pathlib.Path, configs: MaskConfig, overwrite: bool = False
) -> None:
  """Write the mask of the local copy at dataset_path (moby-dick compute-mask) to output_path, with the attributes of
  the copy that say which snapshot it is."""
  dataset = open_store(dataset_path, configs.io_threads)
  mask = get_mask(dataset, configs)
  mask.attrs.update({name: value for name, value in dataset.attrs.items() if str(name).startswith("input_")})
  logger.info(f"Writing {configs.name} ({dict(mask.sizes)}, {int(mask.sum())} unmasked points) to {output_path}")
  mask.to_zarr(output_path, mode="w" if overwrite else "w-", zarr_format=3, consolidated=True)
