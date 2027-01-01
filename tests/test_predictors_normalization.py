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
"""Tests of the normalization wrappers: InputNormalization (inputs and forcings) and OutputNormalization (residuals or
direct targets), alone and nested, with a recording inner predictor in place of the model."""

import logging

import numpy as np
import pytest
import xarray as xr

from mobydick.predictors import base
from mobydick.predictors.normalization import InputNormalization, OutputNormalization
from mobydick.xarray_utils import xarray_jax


class _Recorder(base.Predictor):
  """Inner predictor that records what it is given and predicts constant normalized values."""

  def __init__(self, value: float):
    self.value = value
    self.inputs = self.targets = self.forcings = None

  def __call__(self, inputs, targets_template, forcings, **kwargs):
    self.inputs, self.forcings = inputs, forcings
    return xr.full_like(targets_template, self.value)

  def loss_and_predictions(self, inputs, targets, forcings, **kwargs):
    self.inputs, self.targets, self.forcings = inputs, targets, forcings
    predictions = xr.full_like(targets, self.value)
    loss = ((predictions - targets) ** 2).mean()["x"]
    return (loss, {}), predictions


@pytest.fixture
def data():
  """Inputs of two timesteps, a one-step target, residual scales per latitude, and a forcing."""
  inputs = xr.Dataset({"x": (("time", "lat"), np.array([[1.0, 2.0], [3.0, 5.0]]))}, coords={"time": [0, 1]})
  targets = xr.Dataset({"x": (("time", "lat"), np.array([[4.0, 9.0]]))}, coords={"time": [2]})
  residual_scales = xr.Dataset({"x": ("lat", np.array([0.5, 2.0]))})
  forcings = xr.Dataset({"f": (("time", "lat"), np.array([[10.0, 20.0]]))}, coords={"time": [2]})
  return inputs, targets, residual_scales, forcings


class TestOutputNormalization:
  def test_residuals_normalized_by_residual_scales(self, data):
    """The model is trained on (target - last input) / residual scale; predictions are mapped back."""
    inputs, targets, residual_scales, forcings = data
    inner = _Recorder(value=1.0)
    predictor = OutputNormalization(inner, residual_scales=residual_scales)
    _, predictions = predictor.loss_and_predictions(inputs, targets, forcings=forcings)
    assert inner.targets is not None
    np.testing.assert_allclose(inner.targets["x"].values, [[(4 - 3) / 0.5, (9 - 5) / 2.0]])
    # Normalized predictions of 1 become last input + 1 * residual scale.
    np.testing.assert_allclose(predictions["x"].values, [[3 + 0.5, 5 + 2.0]])
    np.testing.assert_allclose(predictor(inputs, targets, forcings=forcings)["x"].values, [[3.5, 7.0]])
    # Inputs and forcings reach the model unchanged.
    xr.testing.assert_identical(inner.inputs, inputs)
    xr.testing.assert_identical(inner.forcings, forcings)

  def test_targets_predicted_directly_without_residual_scales(self, data):
    """Without residual scales the model predicts the targets themselves."""
    inputs, targets, _, forcings = data
    inner = _Recorder(value=1.0)
    _, predictions = OutputNormalization(inner, residual_scales=None).loss_and_predictions(
      inputs, targets, forcings=forcings
    )
    xr.testing.assert_identical(inner.targets, targets)
    np.testing.assert_allclose(predictions["x"].values, [[1.0, 1.0]])

  def test_direct_targets_normalized_with_scales(self, data):
    """Targets that are not inputs (or all, without residual scales) use the scales and locations, if given."""
    inputs, targets, residual_scales, forcings = data
    targets["y"] = targets["x"] * 0 + 7.0
    scales = xr.Dataset({"y": 2.0, "x": 1.0})
    locations = xr.Dataset({"y": 1.0, "x": 0.0})
    inner = _Recorder(value=1.0)
    predictor = OutputNormalization(inner, residual_scales=residual_scales, scales=scales, locations=locations)
    _, predictions = predictor.loss_and_predictions(inputs, targets, forcings=forcings)
    assert inner.targets is not None
    np.testing.assert_allclose(inner.targets["y"].values, [[(7 - 1) / 2, (7 - 1) / 2]])
    np.testing.assert_allclose(predictions["y"].values, [[1 * 2 + 1, 1 * 2 + 1]])

  def test_log_messages(self, data, caplog):
    """The logged message says whether targets are predicted as residuals or directly."""
    _, _, residual_scales, _ = data
    with caplog.at_level(logging.INFO, logger="mobydick.predictors.normalization"):
      OutputNormalization(_Recorder(0.0), residual_scales=None)
      OutputNormalization(_Recorder(0.0), residual_scales=residual_scales)
    assert "predicted directly" in caplog.text
    assert "predicted as residuals" in caplog.text


class TestInputNormalization:
  def test_inputs_and_forcings_normalized(self, data):
    """Inputs and forcings are normalized for the model; targets and predictions pass unchanged."""
    inputs, targets, _, forcings = data
    scales = xr.Dataset({"x": 2.0, "f": 10.0})
    locations = xr.Dataset({"x": 1.0, "f": 0.0})
    inner = _Recorder(value=1.0)
    predictor = InputNormalization(inner, scales=scales, locations=locations)
    _, predictions = predictor.loss_and_predictions(inputs, targets, forcings=forcings)
    assert inner.inputs is not None and inner.forcings is not None
    np.testing.assert_allclose(inner.inputs["x"].values, (inputs["x"].values - 1) / 2)
    np.testing.assert_allclose(inner.forcings["f"].values, forcings["f"].values / 10)
    xr.testing.assert_identical(inner.targets, targets)
    np.testing.assert_allclose(predictions["x"].values, [[1.0, 1.0]])

  def test_skip_names(self, data):
    """Variables in skip_names (e.g. derived features) are passed unchanged, also when they have scales: those of every
    variable of the training store are computed."""
    inputs, targets, _, forcings = data
    inner = _Recorder(value=1.0)
    InputNormalization(inner, scales=xr.Dataset({"x": 2.0, "f": 3.0}), skip_names=["f"]).loss_and_predictions(
      inputs, targets, forcings=forcings
    )
    xr.testing.assert_identical(inner.forcings, forcings)

  def test_zero_outside_the_sea(self):
    """With sea masks, normalized values are 0 on land, at each level by its own mask, although the store holds 0 there
    and the mean is far from 0, as for raw salinity: the model would otherwise see -mean / std, hundreds of standard
    deviations away. Variables passed as they are keep their values, and dimensions keep their order."""
    lat, level = np.array([0.0, 1.0]), [0, 1]
    salinity = xr.DataArray(
      [[[35.0, 0.0], [0.0, 0.0]]], dims=("time", "level", "lat"), coords={"level": level, "lat": lat}
    )
    inputs = xr.Dataset({"so": salinity, "depth_field": ("lat", [0.3, 0.7])})
    forcings = xr.Dataset({"wind": (("time", "lat"), [[4.0, 8.0]])}, coords={"lat": lat})
    sea = xr.Dataset({"surface": ("lat", [True, False]), "volume": (("level", "lat"), [[True, False], [False, False]])})
    sea = sea.assign_coords(level=level, lat=lat)
    scales = xr.Dataset({"so": ("level", [0.5, 0.1]), "wind": 2.0}, coords={"level": level})
    means = xr.Dataset({"so": ("level", [34.0, 34.7]), "wind": 2.0}, coords={"level": level})
    inner = _Recorder(value=0.0)
    predictor = InputNormalization(inner, scales, means, skip_names=["depth_field"], sea_masks=sea)
    predictor(inputs, inputs[["so"]], forcings=forcings)
    assert inner.inputs is not None and inner.forcings is not None
    assert inner.inputs["so"].dims == ("time", "level", "lat")
    np.testing.assert_allclose(inner.inputs["so"].values, [[[2.0, 0.0], [0.0, 0.0]]])
    np.testing.assert_allclose(inner.forcings["wind"].values, [[1.0, 0.0]])
    np.testing.assert_array_equal(inner.inputs["depth_field"].values, [0.3, 0.7])

  def test_needs_statistics(self):
    """Without scales or locations there is nothing to normalize: the wrapper is not created."""
    with pytest.raises(ValueError, match="needs scales or locations"):
      InputNormalization(_Recorder(0.0), scales=None, locations=None)

  def test_differences_replace_the_earlier_states(self):
    """With difference scales the model gets the last state, normalized, and each earlier state's change to the next one
    over the scale of the changes, in the order of the states; other inputs (static, skipped) are as without them. The
    states can be rebuilt: nothing is lost."""
    states = np.array([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0], [2.0, 1.0]])
    inputs = xr.Dataset(
      {"x": (("time", "lat"), states), "progress": (("time", "lat"), states), "static": ("lat", np.array([1.0, 2.0]))},
      coords={"time": [0, 1, 2, 3], "datetime": ("time", [10, 11, 12, 13])},
    )
    inputs = xarray_jax.wrap_data(inputs, to_jax=True)
    forcings = xr.Dataset({"f": (("time", "lat"), np.array([[10.0, 20.0]]))}, coords={"time": [4]})
    scales, locations = xr.Dataset({"x": 2.0, "static": 1.0}), xr.Dataset({"x": 1.0, "static": 0.0})
    change_scales = xr.Dataset({"x": ("lat", np.array([0.5, 4.0])), "progress": 1.0, "f": 1.0})

    def normalized(difference_scales):
      inner = _Recorder(value=0.0)
      predictor = InputNormalization(
        inner, scales, locations, skip_names=["progress"], difference_scales=difference_scales
      )
      predictor(inputs, forcings, forcings=forcings)
      return inner.inputs, inner.forcings

    (plain, plain_forcings), (changed, changed_forcings) = normalized(None), normalized(change_scales)
    x = np.asarray(xarray_jax.unwrap_data(changed["x"]))
    np.testing.assert_allclose(x[-1], (states[-1] - 1) / 2)
    np.testing.assert_allclose(x[:-1], np.diff(states, axis=0) / [0.5, 4.0])
    np.testing.assert_allclose(states[-1] - np.cumsum((x[:-1] * [0.5, 4.0])[::-1], axis=0)[::-1], states[:-1])
    assert changed["x"].dims == plain["x"].dims
    np.testing.assert_array_equal(changed["x"].time, plain["x"].time)
    for name in ("progress", "static"):
      np.testing.assert_array_equal(xarray_jax.unwrap_data(changed[name]), xarray_jax.unwrap_data(plain[name]))
    xr.testing.assert_identical(changed_forcings, plain_forcings)

  def test_differences_of_forcings_that_are_inputs(self):
    """With difference scales, a forcing that is an input too is given as its change from the last input state (not from an
    earlier one) over the scale of the changes; its earlier states become changes like those of any input. A forcing
    that is not an input, and one passed as it is, are as without them."""
    wind = np.array([[1.0, 2.0], [3.0, 5.0]])
    names = ("wind", "progress")
    inputs = xr.Dataset({name: (("time", "lat"), wind) for name in names}, coords={"time": [0, 1]})
    target = np.array([[4.0, 9.0]])
    forcings = xr.Dataset({name: (("time", "lat"), target) for name in (*names, "sun")}, coords={"time": [2]})
    inputs, forcings = (xarray_jax.wrap_data(values, to_jax=True) for values in (inputs, forcings))
    inner = _Recorder(value=0.0)
    predictor = InputNormalization(
      inner,
      scales=xr.Dataset({"wind": 10.0, "sun": 2.0}),
      locations=xr.Dataset({"wind": 1.0, "sun": 1.0}),
      skip_names=["progress"],
      difference_scales=xr.Dataset({"wind": 0.5, "sun": 7.0, "progress": 7.0}),
    )
    predictor(inputs, forcings, forcings=forcings)
    assert inner.inputs is not None and inner.forcings is not None
    seen, seen_forcings = xarray_jax.unwrap_data(inner.inputs["wind"]), inner.forcings
    np.testing.assert_allclose(seen, [[(3 - 1) / 0.5, (5 - 2) / 0.5], [(3 - 1) / 10, (5 - 1) / 10]])
    np.testing.assert_allclose(xarray_jax.unwrap_data(seen_forcings["wind"]), [[(4 - 3) / 0.5, (9 - 5) / 0.5]])
    np.testing.assert_allclose(xarray_jax.unwrap_data(seen_forcings["sun"]), (target - 1) / 2)
    np.testing.assert_allclose(xarray_jax.unwrap_data(seen_forcings["progress"]), target)
    assert seen_forcings["wind"].dims == ("time", "lat")
    np.testing.assert_array_equal(seen_forcings["wind"].time, [2])

  def test_differences_of_one_state_change_nothing(self, data):
    """With one input state there are no differences: the inputs are the same with and without their scales."""
    inputs, targets, residual_scales, forcings = data
    seen = []
    for difference_scales in (None, residual_scales):
      inner = _Recorder(value=0.0)
      scales = xr.Dataset({"x": 2.0, "f": 1.0})
      InputNormalization(inner, scales, difference_scales=difference_scales)(
        inputs.isel(time=[-1]), targets, forcings=forcings
      )
      seen.append(inner.inputs)
    xr.testing.assert_identical(*seen)


def test_nested(data):
  """OutputNormalization outside InputNormalization: the model sees normalized inputs and normalized residuals,
  computed from the original inputs; predictions come back in the original domain."""
  inputs, targets, residual_scales, forcings = data
  inner = _Recorder(value=1.0)
  predictor = OutputNormalization(
    InputNormalization(inner, scales=xr.Dataset({"x": 10.0, "f": 1.0})), residual_scales=residual_scales
  )
  _, predictions = predictor.loss_and_predictions(inputs, targets, forcings=forcings)
  assert inner.inputs is not None and inner.targets is not None
  np.testing.assert_allclose(inner.inputs["x"].values, inputs["x"].values / 10)
  np.testing.assert_allclose(inner.targets["x"].values, [[(4 - 3) / 0.5, (9 - 5) / 2.0]])
  np.testing.assert_allclose(predictions["x"].values, [[3.5, 7.0]])
