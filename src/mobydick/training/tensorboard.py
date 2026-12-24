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
"""TensorBoard logging of the training metrics, on process 0."""

import pathlib

import jax

from mobydick.training.predictor import JAXLossAndDiagnostics


class TensorboardLogger:
  def __init__(self, tb_path: pathlib.Path):
    # Tensorflow should be imported after jax initialization, see: https://github.com/google/flax/issues/4942
    if not jax.distributed.is_initialized():
      raise ValueError(
        "JAX distributed should be initialized beforehand, see: https://github.com/google/flax/issues/4942."
      )
    else:
      _ = jax.devices()
      import tensorflow as tf

      # TODO: could this be set using environment variables?
      tf.config.experimental.set_visible_devices([], "GPU")
      from tensorflow import summary

      self._summary = summary
      self._summary_writer = summary.create_file_writer(str(tb_path))

  def log(
    self,
    current_step: int,
    train_metrics: JAXLossAndDiagnostics,
    lr: float | None = None,
    prefix: str = "train",
  ) -> None:
    """Write the metrics of a step on process 0 (other processes do nothing, and wait for nothing)."""
    if jax.process_index() != 0:
      return
    loss, diagnostics = jax.device_get(train_metrics)
    with self._summary_writer.as_default():
      self._summary.scalar(f"{prefix}/loss", loss, step=current_step)
      for key, value in diagnostics.items():
        self._summary.scalar(f"{prefix}/{key}", value, step=current_step)
      if lr is not None:
        self._summary.scalar("learning_rate", lr, step=current_step)

  def log_rollouts(self, current_step: int, metrics: JAXLossAndDiagnostics) -> None:
    """Write the losses of the rollouts (arrays over their steps): the mean over the steps, and that of each step."""
    if jax.process_index() != 0:
      return
    loss, diagnostics = jax.device_get(metrics)
    with self._summary_writer.as_default():
      for key, values in {"loss": loss, **diagnostics}.items():
        self._summary.scalar(f"rollout/{key}", values.mean(), step=current_step)
        for index, value in enumerate(values, start=1):
          self._summary.scalar(f"rollout_{key}/step_{index:02d}", value, step=current_step)
