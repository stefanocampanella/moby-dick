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
"""Errors of a saved model over the validation days, in the units of the fields, beside those of persistence.

The loss of training has no unit and is averaged over the days. Here the squared errors are kept per day, variable and
level, so that models can be compared by season and depth. The error of a predicted anomaly is that of the field, as the
normal is known for both days: models of anomalies and of raw fields are compared by the same numbers. Their references
differ: the persistence of an anomaly follows the seasonal cycle, that of a raw field does not.
"""

import logging
import pathlib
from typing import Any

import haiku as hk
import jax
import numpy as np
import xarray as xr

from mobydick.data import pipeline
from mobydick.training.config import TrainingConfig
from mobydick.training.inputs import read_inputs
from mobydick.training.predictor import get_predictor
from mobydick.training.saved_model import SavedModelSettings, get_settings, load_model
from mobydick.xarray_utils import xarray_jax

logger = logging.getLogger(__name__)

FORECASTS = ("model", "persistence")


def check_settings(saved: SavedModelSettings, current: SavedModelSettings) -> None:
  """The settings, the scales and the graphs are those the model was trained with: with others (the store of raw fields
  for a model of anomalies, another mesh) it would give wrong predictions, not an error."""
  names = [name for name in SavedModelSettings.model_fields if name not in ("description", "license")]
  if different := [name for name in names if getattr(saved, name) != getattr(current, name)]:
    raise ValueError(f"The model was trained with other settings (with --set?): {', '.join(different)} differ")


def mean_squared_error(prediction: xr.DataArray, target: xr.DataArray, weights: xr.DataArray) -> xr.DataArray:
  """The mean over the globe of the squared error, its points weighted, per level if there are levels. Points of weight 0
  are left out, whatever they hold (a target that is not an input is predicted as missing there)."""
  points = ("lat", "lon")
  errors = xr.where(weights > 0, prediction - target, 0.0)
  return (errors**2 * weights).sum(points) / weights.sum(points)


def evaluate(configs: TrainingConfig, model_path: pathlib.Path) -> xr.Dataset:
  """The mean squared error of each target variable, by forecast (FORECASTS), day of the target and level, over the
  validation days of the settings, on the points of the loss. It runs in one process, on one device."""
  if configs.validation is None:
    raise ValueError("The settings have no [validation] table, which says how many days to evaluate")
  model = load_model(model_path)
  graphs, dataset, task, scales, loss_masks, sea_area, sea_masks = read_inputs(configs)
  check_settings(model.settings, get_settings(configs, task, scales, graphs.digest()))
  weights = {
    name: (sea_area["volume" if "level" in mask.dims else "surface"] * mask).astype(np.float32)
    for name, mask in loss_masks.items()
  }
  arrays = (*scales, loss_masks, sea_area, sea_masks, xr.Dataset(weights))
  static_data = xarray_jax.wrap_data(arrays, to_jax=True, np_contiguous=False)

  @hk.without_apply_rng
  @hk.transform
  def errors(inputs: xr.Dataset, targets: xr.Dataset, forcings: xr.Dataset, static_data: tuple[xr.Dataset, ...]):
    mean, std, diff_std, loss_masks, sea_area, sea_masks, weights = static_data
    predictor = get_predictor(
      configs=configs,
      task=task,
      graphs=graphs,
      mean_by_level=mean,
      stddev_by_level=std,
      loss_masks=loss_masks,
      diffs_stddev_by_level=diff_std,
      sea_area=sea_area,
      sea_masks=sea_masks,
    )
    predictions = predictor(inputs, targets, forcings)
    result = {}
    for name in task.target_variables:
      target = targets[name].isel(time=0)
      # A target that is not an input has no persistence.
      persistence = inputs[name].isel(time=-1) if name in inputs else xr.full_like(target, np.nan)
      candidates = (predictions[name].isel(time=0), persistence)
      values = [mean_squared_error(candidate, target, weights[name]) for candidate in candidates]
      result[name] = jax.numpy.stack([xarray_jax.unwrap_data(value.isel(batch=0)) for value in values])
    return result

  sections: dict[str, Any] = {
    "task": configs.task,
    "store": configs.dataset,
    "grain_dataset": configs.grain_dataset.model_copy(update={"local_batch_size": 1}),
    "dataset": dataset,
    "num_samples": configs.validation.num_samples,
  }
  windows, times = pipeline.get_validation_dataset(**sections), pipeline.get_validation_times(**sections)
  apply = jax.jit(errors.apply)
  days = []
  for index, time in enumerate(times):
    days.append(jax.device_get(apply(model.params, *xarray_jax.device_put(windows[index]), static_data)))
    logger.info(f"Evaluated {str(time)[:10]} ({index + 1} of {len(times)})")

  result = {}
  for name in task.target_variables:
    dims = ("time", "forecast", *(("depth",) if "level" in dataset[name].dims else ()))
    units = dataset[name].attrs.get("units", "1")
    attrs = {"long_name": f"mean squared error of {name} over the sea", "units": f"({units})2"}
    result[name] = xr.DataArray(np.stack([day[name] for day in days]), dims=dims, attrs=attrs)
  coordinates = {"time": times, "forecast": list(FORECASTS), "depth": dataset["depth"].values}
  attrs = {name: value for name, value in dataset.attrs.items() if name in ("input_dataset_snapshot", "anomalies")}
  return xr.Dataset(result, coords=coordinates, attrs={"model": model_path.name, **attrs})


def summary(errors: xr.Dataset) -> str:
  """The root mean square errors over all the days, as a table with one line per variable and level."""
  lines = [f"{'':>18} {'model':>10} {'persistence':>12} {'ratio':>7}"]
  for name, values in np.sqrt(errors.mean("time")).items():
    for depth in values["depth"].values if "depth" in values.dims else [None]:
      model, persistence = (values if depth is None else values.sel(depth=depth)).values
      label = str(name) if depth is None else f"{name} {depth:,.0f} m"
      lines.append(f"{label:>18} {model:10.4g} {persistence:12.4g} {model / persistence:7.3f}")
  return "\n".join(lines)
