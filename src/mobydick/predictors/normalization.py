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
"""Wrappers for Predictors which allow them to work with normalized data.

`InputNormalization` normalizes the inputs and forcings the wrapped predictor sees; `OutputNormalization` makes it
predict normalized residuals (or targets) and translates its predictions back to the original domain. They can be
used separately or nested (`OutputNormalization` outside).
"""

import logging
from collections.abc import Iterable

import xarray

from mobydick.predictors import base
from mobydick.xarray_utils import xarray_tree

logger = logging.getLogger(__name__)


def normalize[Values: (xarray.Dataset, xarray.DataArray)](
  values: Values,
  scales: xarray.Dataset | None,
  locations: xarray.Dataset | None,
  skip_names: Iterable[str] | None = None,
) -> Values:
  """Normalize variables using the given scales and (optionally) locations; those in skip_names are returned as they are."""
  skip_names = skip_names or ()

  def normalize_array(array):
    if array.name is None:
      raise ValueError("Can't look up normalization constants because array has no name.")
    if array.name in skip_names:
      return array
    if locations is not None:
      if array.name in locations:
        array = array - locations[array.name].astype(array.dtype)
      else:
        logger.warning("No normalization location found for %s", array.name)
    if scales is not None:
      if array.name in scales:
        array = array / scales[array.name].astype(array.dtype)
      else:
        logger.warning("No normalization scale found for %s", array.name)
    return array

  return xarray_tree.map_structure(normalize_array, values)


def unnormalize[Values: (xarray.Dataset, xarray.DataArray)](
  values: Values,
  scales: xarray.Dataset | None,
  locations: xarray.Dataset | None,
) -> Values:
  """Unnormalize variables using the given scales and (optionally) locations."""

  def unnormalize_array(array):
    if array.name is None:
      raise ValueError("Can't look up normalization constants because array has no name.")
    if scales is not None:
      if array.name in scales:
        array = array * scales[array.name].astype(array.dtype)
      else:
        logger.warning("No normalization scale found for %s", array.name)
    if locations is not None:
      if array.name in locations:
        array = array + locations[array.name].astype(array.dtype)
      else:
        logger.warning("No normalization location found for %s", array.name)
    return array

  return xarray_tree.map_structure(unnormalize_array, values)


class InputNormalization(base.Predictor):
  """Normalizes inputs and forcings with `scales` and (optionally) `locations`; targets and predictions unchanged.

  Variables in `skip_names` (static fields, and derived features already in [-1, 1]) are passed unchanged. With
  `sea_masks` (training.loss_masks.get_sea_masks), normalized variables are 0 outside the sea at their level: the 0 the
  store holds there would become -mean / std, which for raw fields is far from any value of the sea. Nest it inside
  `OutputNormalization`, which needs the original inputs to compute residuals.

  With `difference_scales`, the input variables they name are given as their last state, normalized as above, and, in
  place of each earlier state, the change from it to the next one, over the difference scale: the same information (a
  linear change of variables), with the small changes between similar states at the scale of the other inputs. Forcings
  that are inputs too (e.g. the atmosphere, given up to today and at the target time) are given as their change from the
  last input state, over the same scale.
  """

  def __init__(
    self,
    predictor: base.Predictor,
    scales: xarray.Dataset | None,
    locations: xarray.Dataset | None = None,
    skip_names: Iterable[str] | None = None,
    sea_masks: xarray.Dataset | None = None,
    difference_scales: xarray.Dataset | None = None,
  ):
    if scales is None and locations is None:
      raise ValueError("InputNormalization needs scales or locations: without them, do not wrap the predictor.")
    self._predictor = predictor
    self._scales = scales
    self._locations = locations
    self._skip_names = skip_names or ()
    self._sea_masks = sea_masks
    self._difference_scales = difference_scales

  def _mask_land(self, values: xarray.Dataset) -> xarray.Dataset:
    if self._sea_masks is None:
      return values
    masks = self._sea_masks
    return values.assign(
      {
        name: array.where(masks["volume" if "level" in array.dims else "surface"], 0).transpose(*array.dims)
        for name, array in values.items()
        if name not in self._skip_names
      }
    )

  def _difference(self, inputs: xarray.Dataset, normalized: xarray.Dataset) -> xarray.Dataset:
    """`normalized`, the normalized `inputs`, with differences in place of the states before the last."""
    if self._difference_scales is None:
      return normalized

    def replace(name):
      states = inputs[name]
      changes = normalize(states.diff("time", label="lower"), self._difference_scales, None)
      last = normalized[name].isel(time=slice(-1, None))
      return xarray.concat([changes, last], dim="time").transpose(*states.dims)

    names = [
      name
      for name in inputs
      if name in self._difference_scales and name not in self._skip_names and inputs[name].sizes.get("time", 1) > 1
    ]
    return normalized.assign({name: replace(name) for name in names})

  def _difference_forcings(
    self, inputs: xarray.Dataset, forcings: xarray.Dataset, normalized: xarray.Dataset
  ) -> xarray.Dataset:
    """`normalized`, the normalized `forcings`, with the change from the last state for those that are inputs too."""
    if self._difference_scales is None:
      return normalized
    names = [
      name for name in forcings if name in inputs and name in self._difference_scales and name not in self._skip_names
    ]
    changes = {name: forcings[name] - inputs[name].isel(time=-1, drop=True) for name in names}
    return normalized.assign(
      {
        name: normalize(change.rename(name), self._difference_scales, None).transpose(*forcings[name].dims)
        for name, change in changes.items()
      }
    )

  def _normalize(self, inputs: xarray.Dataset, forcings: xarray.Dataset) -> tuple[xarray.Dataset, xarray.Dataset]:
    norm_inputs = normalize(inputs, self._scales, self._locations, skip_names=self._skip_names)
    norm_forcings = normalize(forcings, self._scales, self._locations, skip_names=self._skip_names)
    return (
      self._mask_land(self._difference(inputs, norm_inputs)),
      self._mask_land(self._difference_forcings(inputs, forcings, norm_forcings)),
    )

  def __call__(
    self, inputs: xarray.Dataset, targets_template: xarray.Dataset, forcings: xarray.Dataset, **kwargs
  ) -> xarray.Dataset:
    norm_inputs, norm_forcings = self._normalize(inputs, forcings)
    return self._predictor(inputs=norm_inputs, targets_template=targets_template, forcings=norm_forcings, **kwargs)

  def loss(
    self, inputs: xarray.Dataset, targets: xarray.Dataset, forcings: xarray.Dataset, **kwargs
  ) -> base.LossAndDiagnostics:
    loss_and_diagnostics, _ = self.loss_and_predictions(inputs=inputs, targets=targets, forcings=forcings, **kwargs)
    return loss_and_diagnostics

  def loss_and_predictions(  # pytype: disable=signature-mismatch  # jax-ndarray
    self, inputs: xarray.Dataset, targets: xarray.Dataset, forcings: xarray.Dataset, **kwargs
  ) -> tuple[base.LossAndDiagnostics, xarray.Dataset]:
    norm_inputs, norm_forcings = self._normalize(inputs, forcings)
    return self._predictor.loss_and_predictions(inputs=norm_inputs, targets=targets, forcings=norm_forcings, **kwargs)


class OutputNormalization(base.Predictor):
  """Makes the inner predictor predict normalized residuals, or normalized targets, and maps its predictions back.

  - With `residual_scales`, a target variable that is also an input is predicted as the residual (target - last
    input) / residual scale, which roughly standardizes the targets (as GraphCast does).
  - Other target variables (or all of them, without `residual_scales`) are predicted directly, normalized with
    `scales` and `locations` if given.

  The loss of the inner predictor is computed on the normalized values, so the normalization also weights the
  variables against each other. It needs the original inputs: wrap `InputNormalization`, not the other way round.
  """

  def __init__(
    self,
    predictor: base.Predictor,
    residual_scales: xarray.Dataset | None,
    scales: xarray.Dataset | None = None,
    locations: xarray.Dataset | None = None,
  ):
    self._predictor = predictor
    self._residual_scales = residual_scales
    self._scales = scales
    self._locations = locations
    if residual_scales is None:
      logger.info("No residual scales: target variables are predicted directly.")
    else:
      logger.info("Target variables that are inputs are predicted as residuals divided by the residual scales.")

  def _is_residual(self, name, inputs: xarray.Dataset) -> bool:
    return self._residual_scales is not None and name in inputs

  def _normalize_target(self, inputs: xarray.Dataset, target: xarray.DataArray) -> xarray.DataArray:
    if target.sizes.get("time") != 1:
      raise ValueError("OutputNormalization only supports predicting a single timestep.")
    if self._is_residual(target.name, inputs):
      residual = target - inputs[target.name].isel(time=-1)
      return normalize(residual, self._residual_scales, None)
    return normalize(target, self._scales, self._locations)

  def _unnormalize_prediction(self, inputs: xarray.Dataset, prediction: xarray.DataArray) -> xarray.DataArray:
    if prediction.sizes.get("time") != 1:
      raise ValueError("OutputNormalization only supports predicting a single timestep.")
    if self._is_residual(prediction.name, inputs):
      residual = unnormalize(prediction, self._residual_scales, None)
      return residual + inputs[prediction.name].isel(time=-1)
    return unnormalize(prediction, self._scales, self._locations)

  def __call__(
    self, inputs: xarray.Dataset, targets_template: xarray.Dataset, forcings: xarray.Dataset, **kwargs
  ) -> xarray.Dataset:
    norm_predictions = self._predictor(inputs=inputs, targets_template=targets_template, forcings=forcings, **kwargs)
    return xarray_tree.map_structure(lambda pred: self._unnormalize_prediction(inputs, pred), norm_predictions)

  def loss(
    self, inputs: xarray.Dataset, targets: xarray.Dataset, forcings: xarray.Dataset, **kwargs
  ) -> base.LossAndDiagnostics:
    loss_and_diagnostics, _ = self.loss_and_predictions(inputs=inputs, targets=targets, forcings=forcings, **kwargs)
    return loss_and_diagnostics

  def loss_and_predictions(  # pytype: disable=signature-mismatch  # jax-ndarray
    self, inputs: xarray.Dataset, targets: xarray.Dataset, forcings: xarray.Dataset, **kwargs
  ) -> tuple[base.LossAndDiagnostics, xarray.Dataset]:
    """The loss computed on normalized targets, with predictions mapped back to the original domain."""
    norm_targets = xarray_tree.map_structure(lambda target: self._normalize_target(inputs, target), targets)
    (loss, scalars), norm_predictions = self._predictor.loss_and_predictions(
      inputs=inputs, targets=norm_targets, forcings=forcings, **kwargs
    )
    predictions = xarray_tree.map_structure(lambda pred: self._unnormalize_prediction(inputs, pred), norm_predictions)
    return (loss, scalars), predictions
