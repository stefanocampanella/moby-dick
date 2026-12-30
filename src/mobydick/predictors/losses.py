# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2024 Stefano Campanella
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
#
# Modified by Stefano Campanella for the ocean version of GraphCast; the changes are in the git history.
"""Loss functions (and terms for use in loss functions) used for weather."""

import functools
import math
from collections.abc import Callable, Hashable, Mapping
from typing import Any, Protocol

import jax.numpy as jnp
import numpy as np
import xarray as xr

from mobydick.xarray_utils import xarray_tree

LossAndDiagnostics = tuple[xr.DataArray, Mapping[Hashable, xr.DataArray]]


class LossFunction(Protocol):
  """A loss function.

  This is a protocol so it's fine to use a plain function which 'quacks like'
  this. This is just to document the interface.
  """

  def __call__(self, predictions: xr.Dataset, targets: xr.Dataset, **optional_kwargs) -> LossAndDiagnostics:
    """Computes a loss function.

    Args:
      predictions: Dataset of predictions.
      targets: Dataset of targets.
      **optional_kwargs: Implementations may support extra optional kwargs.

    Returns:
      loss: A DataArray with dimensions ('batch',) containing losses for each
        element of the batch. These will be averaged to give the final
        loss, locally and across replicas.
      diagnostics: Mapping of additional quantities to log by name alongside the
        loss. These will will typically correspond to terms in the loss. They
        should also have dimensions ('batch',) and will be averaged over the
        batch before logging.
    """


def weighted_mse(
  predictions: xr.Dataset,
  targets: xr.Dataset,
  per_variable_weights: Mapping[str, float] | None = None,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
) -> LossAndDiagnostics:
  """Variable- and area-weighted, masked MSE loss (see get_weighted_loss)."""

  def squared_error(prediction: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    return (prediction - target) ** 2

  weighted_mse_fn = get_weighted_loss(
    squared_error,
    per_variable_weights=per_variable_weights,
    mask=mask,
    area=area,
  )
  return weighted_mse_fn(predictions, targets)


def weighted_tweedie_deviance(
  predictions: xr.Dataset,
  targets: xr.Dataset,
  per_variable_weights: Mapping[str, float] | None = None,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
  p: float = 0.0,
) -> LossAndDiagnostics:
  """Variable- and area-weighted, masked Tweedie deviance loss (see get_weighted_loss)."""

  def tweedie_deviance(prediction: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    assert prediction.shape == target.shape, "Predictions and targets shapes must match"

    return (2 / ((1 - p) * (2 - p))) * (
      target ** (2 - p) - 2 * (2 - p) * target * prediction ** (1 - p) + (1 - p) * prediction ** (2 - p)
    )

  weighted_tweedie_deviance_fn = get_weighted_loss(
    tweedie_deviance,
    per_variable_weights=per_variable_weights,
    mask=mask,
    area=area,
  )
  return weighted_tweedie_deviance_fn(predictions, targets)


def get_weighted_loss(
  loss_fn: Callable[[xr.DataArray, xr.DataArray], xr.DataArray],
  per_variable_weights: Mapping[str, float] | None = None,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
) -> Callable[[xr.Dataset, xr.Dataset], LossAndDiagnostics]:
  """Returns a Dataset function that computes the variable- and area-weighted, masked loss of a loss function.

  Within a level, points are weighted by their sea area: `area` (training.loss_masks.get_sea_area) has the variables
  `surface` (lat, lon), for variables without levels, and `volume` (level, lat, lon). Without it, points count equally.
  All levels weigh the same.
  """

  @functools.wraps(loss_fn)
  def weighted_loss(predictions: xr.Dataset, targets: xr.Dataset) -> LossAndDiagnostics:
    loss_per_variable_fn = get_weighted_loss_per_variable(
      loss_fn,
      mask=mask,
      area=area,
    )
    losses: xr.Dataset = xarray_tree.map_structure(loss_per_variable_fn, predictions, targets)
    return sum_per_variable_losses(dict(losses.data_vars), per_variable_weights)

  return weighted_loss


def get_weighted_loss_per_variable(
  loss_fn: Callable[[xr.DataArray, xr.DataArray], xr.DataArray],
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
) -> Callable[[xr.DataArray, xr.DataArray], xr.DataArray]:
  """Returns a DataArray function that computes the area-weighted, masked loss of a loss function (get_weighted_loss)."""

  @functools.wraps(loss_fn)
  def weighted_loss_per_variable_fn(prediction: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    loss = loss_fn(prediction, target)
    cell_area = None if area is None else area["volume" if "level" in target.dims else "surface"]
    variable_mask = mask[target.name] if isinstance(mask, xr.Dataset) else mask
    return _weighted_mean_preserving_batch(loss, variable_mask, cell_area)

  return weighted_loss_per_variable_fn


def _weighted_mean_preserving_batch(
  loss: xr.DataArray,
  mask: xr.DataArray | None,
  cell_area: xr.DataArray | None,
) -> xr.DataArray:
  """Area-weighted mean over the points of the mask, per level, then the mean over the levels, divided by their number: the
  weight of a variable without levels that is to count as one with levels is 1 / number of levels.

  Masked points do not count, so variables and levels are not down-weighted by their number of masked points; levels
  without points contribute 0.
  """
  # Sums in float32: xarray rejects bfloat16 in sums, which would also lose precision over many points. The result
  # has the dtype of the loss (Bfloat16Cast expects bfloat16).
  dtype = loss.dtype
  loss = loss.astype(np.float32)
  spatial = [d for d in loss.dims if d not in ("batch", "level")]
  weights = None if cell_area is None else cell_area.astype(np.float32)
  if mask is not None:
    loss = loss.where(mask, 0.0)
    weights = mask.astype(np.float32) if weights is None else weights * mask.astype(np.float32)
  if weights is None:
    per_level = loss.mean(spatial, skipna=False)
  else:
    total = (loss * weights).sum(spatial, skipna=False)
    # Sum of the weights over the dimensions of the loss: those the weights lack (e.g. time) count by their size.
    norm = weights.sum([d for d in spatial if d in weights.dims], skipna=False) * math.prod(
      loss.sizes[d] for d in spatial if d not in weights.dims
    )
    per_level = total / norm.where(norm > 0, 1.0)
  if "level" in per_level.dims:
    per_level = per_level.mean("level", skipna=False) / per_level.sizes["level"]
  return per_level.astype(dtype)


def sum_per_variable_losses(
  per_variable_losses: Mapping[Hashable, xr.DataArray],
  weights: Mapping[Any, np.floating | float] | None = None,
) -> LossAndDiagnostics:
  """Weighted sum of per-variable losses."""
  weights = weights or {}
  if not set(weights.keys()).issubset(set(per_variable_losses.keys())):
    raise ValueError(
      "Passing a weight that does not correspond to any variable "
      f"{set(weights.keys()) - set(per_variable_losses.keys())}"
    )

  weighted_per_variable_losses = {
    name: jnp.array(weights.get(name, 1.0), dtype=loss.dtype) * loss for name, loss in per_variable_losses.items()
  }
  total = xr.concat(weighted_per_variable_losses.values(), dim="variable", join="exact").sum(
    dim="variable", skipna=False
  )
  return total, per_variable_losses
