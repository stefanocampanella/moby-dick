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
"""Read Icechunk repositories: a local path, or s3://bucket/prefix read anonymously, at a branch, tag or snapshot."""

import logging

import icechunk
import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def _repository(location: str, region: str | None) -> icechunk.Repository:
  """Open the Icechunk repository at a local path or at s3://bucket/prefix (read anonymously, in region; None: the
  region of the environment, which the S3 client requires)."""
  if location.startswith("s3://"):
    bucket, _, prefix = location.removeprefix("s3://").partition("/")
    storage = icechunk.s3_storage(bucket=bucket, prefix=prefix.rstrip("/") or None, region=region, anonymous=True)
  elif "://" in location:
    raise ValueError(f"{location}: expected a local path or s3://bucket/prefix")
  else:
    storage = icechunk.local_filesystem_storage(location)
  return icechunk.Repository.open(storage)


def read_session(location: str, ref: str = "main", region: str | None = None) -> icechunk.Session:
  """A read-only session of the repository at location, at a branch, a tag or a snapshot id (tried in this order);
  region: that of a repository on S3."""
  logger.info(f"Opening {location} at {ref}")
  repository = _repository(location, region)
  if ref in repository.list_branches():
    return repository.readonly_session(branch=ref)
  if ref in repository.list_tags():
    return repository.readonly_session(tag=ref)
  return repository.readonly_session(snapshot_id=ref)


def open_input(session: icechunk.Session, group: str | None = None) -> xr.Dataset:
  """Open a group of an Icechunk session lazily, without Dask: `standardize` chunks the arrays as they are written
  (with one Dask chunk per Zarr chunk, a chunk is one day and level, so the shards would hold one level).

  Data variables are undecoded (e.g. masks keep their integer type); coordinates are decoded by xarray. Undecoded
  variables keep their `_FillValue` among the attributes, where it would become the fill value of the outputs (a NaN
  fill of a float mask turns into `True` in the boolean mask store, so that every sea point reads as missing): that of
  floats, whose missing values are NaN, is dropped. That of integers says which value is missing, and is kept.
  """
  dataset = xr.open_zarr(session.store, group=group, consolidated=False, mask_and_scale=False, chunks=None)
  for variable in dataset.variables.values():
    if np.issubdtype(variable.dtype, np.floating):
      variable.attrs.pop("_FillValue", None)
  return dataset


def provenance(**sessions: tuple[str, icechunk.Session]) -> dict[str, str]:
  """Attributes recording the repository and snapshot of each input, e.g. input_dataset, input_dataset_snapshot."""
  attrs = {}
  for name, (location, session) in sessions.items():
    attrs[f"input_{name}"] = location
    attrs[f"input_{name}_snapshot"] = session.snapshot_id
  return attrs
