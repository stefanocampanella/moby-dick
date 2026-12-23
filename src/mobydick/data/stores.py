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

import json
import logging
from collections.abc import Hashable, Iterable, Mapping
from typing import Any, NamedTuple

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


# What the daily changes of a variable depend on, whether it is written as an anomaly or as it is.
_SAME_DAYS = ("input_dataset_snapshot", "climatology_period")


def _provenance(attrs: Mapping[Hashable, Any], names: Iterable[str]) -> dict[str, Any]:
  """The attributes named, with the settings of the store that change its values ("settings.masks") among them; not
  those of its layout and of the threads that wrote it."""
  settings = json.loads(attrs.get("settings", "{}"))
  return {
    name: settings.get(name.removeprefix("settings.")) if name.startswith("settings.") else attrs.get(name)
    for name in names
  }


def _check_provenance(label: str, scales: xr.Dataset, store: xr.Dataset, names: Iterable[str]) -> None:
  ours, theirs = _provenance(scales.attrs, names), _provenance(store.attrs, names)
  for name, value in ours.items():
    if value != theirs[name]:
      raise ValueError(
        f"The {label} are not those of the training store: {name} is {value!r}, and {theirs[name]!r} in the store. "
        "Compute them with moby-dick compute-scales"
      )


def check_residual_scales(residual_scales: xr.Dataset, store: xr.Dataset, targets: Iterable[str]) -> None:
  """The daily changes of another store normalize the residuals: it may differ in what is an anomaly, but not in the
  dataset (another resolution has scales of the same shape) nor in the days; and it has the target variables."""
  _check_provenance("residual scales", residual_scales, store, _SAME_DAYS)
  if missing := sorted(set(targets) - set(residual_scales)):
    raise ValueError(f"No residual scales for the target variables {missing}")


def check_scales(scales: Scales, store: xr.Dataset, names: Iterable[str], skip_names: Iterable[str]) -> None:
  """The scales are those of the training store: anomalies and raw fields have the same variables, and scales that differ
  by an order of magnitude. And every variable is either normalized or listed as passed as it is: a field in its units (a
  pressure of 1e5 Pa) must not reach the model unnoticed."""
  values = ("anomalies", "climatology_settings", "settings.masks", "settings.unnormalized", "settings.toa")
  _check_provenance("scales", scales.mean, store, (*_SAME_DAYS, *values))
  if missing := sorted(set(names) - set(skip_names) - set(scales.mean.data_vars)):
    raise ValueError(f"No scales for {missing}: list the variables to pass as they are in normalization.skip_names")
