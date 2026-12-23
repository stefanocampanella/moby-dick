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
"""The stores training reads: the training store (opened lazily) and its scales, with the task levels."""

import logging
from collections.abc import Iterable
from typing import NamedTuple

import xarray as xr

from mobydick.data.config import StoreConfig
from mobydick.data.scales import STATISTICS
from mobydick.data.source import LevelSelection, open_store, open_training_store, select_levels
from mobydick.task import Levels, LevelSlice

logger = logging.getLogger(__name__)


def level_selection(levels: Levels) -> LevelSelection:
  if isinstance(levels, LevelSlice):
    return slice(levels.start, levels.stop, levels.step)
  if levels == "all":
    return slice(None)
  return list(levels)


def get_dataset(store: StoreConfig, levels: Levels) -> xr.Dataset:
  """Open the training store lazily, with the task levels and all timesteps."""
  logger.info(f"Opening the training store {store.path}")
  return open_training_store(store.path, level_selection(levels), io_threads=store.io_threads)


class Scales(NamedTuple):
  """The statistics of the training store by which training normalizes, per variable and task level (float32)."""

  mean: xr.Dataset
  std: xr.Dataset
  diff_std: xr.Dataset


def get_scales(path: str, levels: Levels) -> Scales:
  """Load the statistics written by moby-dick compute-scales, with the task levels."""
  logger.info(f"Loading the scales from {path}")
  scales = select_levels(open_store(path, io_threads=1), level_selection(levels)).load()
  return Scales(*(scales.sel(statistic=statistic, drop=True) for statistic in STATISTICS))


def check_scales(scales: Scales, store: xr.Dataset, names: Iterable[str], skip_names: Iterable[str]) -> None:
  """The scales are those of the training store: anomalies and raw fields have the same variables, and scales that differ
  by an order of magnitude. And every variable is either normalized or listed as passed as it is: a field in its units (a
  pressure of 1e5 Pa) must not reach the model unnoticed."""
  for name in ("input_dataset_snapshot", "anomalies", "climatology_settings"):
    if scales.mean.attrs.get(name) != store.attrs.get(name):
      raise ValueError(
        f"The scales are not those of the training store: {name} is {scales.mean.attrs.get(name)!r}, and "
        f"{store.attrs.get(name)!r} in the store. Compute them with moby-dick compute-scales"
      )
  if missing := sorted(set(names) - set(skip_names) - set(scales.mean.data_vars)):
    raise ValueError(f"No scales for {missing}: list the variables to pass as they are in normalization.skip_names")
