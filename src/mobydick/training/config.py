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
"""Validated training settings, independent of the training runtime."""

from typing import Annotated, Literal

from pydantic import (
  BaseModel,
  ConfigDict,
  Field,
  NonNegativeInt,
  PositiveInt,
  model_validator,
)

from mobydick.config import DataPath
from mobydick.data.config import GrainDatasetConfig, StoreConfig
from mobydick.graphs.config import GraphStoreConfig
from mobydick.leviathan.config import LeviathanConfig
from mobydick.task import Task


class MaskConfig(BaseModel):
  """The value of missing inputs and targets."""

  model_config = ConfigDict(extra="forbid")

  fill_value: float


class PolicyConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  offload_step_inputs: bool = Field(
    default=False,
    description="Keep the inputs of the message passing steps (encoder and GNN decoder included), which the backward pass "
    "recomputes the steps from, in pinned host memory instead of on the device: the memory of the device then hardly "
    "depends on the number of steps, at the cost of the transfers. The inputs of the interpolating decoder stay on the "
    "device. Use it with prevent_cse.",
  )
  compress_step_inputs: bool = Field(
    default=False,
    description="Keep the same inputs in 8 bits, scaled by the largest value of each node or edge: half the memory of "
    "bfloat16, on the device or, with offload_step_inputs, on the host. The predictions do not change; the gradients do, "
    "slightly, as the backward pass recomputes the steps from the rounded inputs, and second derivatives are wrong, without an "
    "error. Use it with prevent_cse.",
  )
  prevent_cse: bool = Field(
    default=True,
    description="Prevent XLA from merging the recomputation of rematerialized blocks with their forward pass, which would "
    "keep the activations that remat should discard. Steps in a scan do not need it and are left out.",
  )
  scan: bool = Field(
    default=False,
    description="Run the message passing steps of the processor in a scan instead of unrolling them.",
  )
  edge_chunk_size: NonNegativeInt = Field(
    default=0,
    description="If positive, embed and update edge sets with more edges in chunks of this many edges, one after the other, "
    "so that only one chunk of gathered features and MLP intermediates is alive at a time. 0: off.",
  )
  gradient_parts: PositiveInt = Field(
    default=1,
    description="Run the backward pass on this many parts of the ocean, one after the other, each with the surroundings "
    "its predictions depend on (the halo): what it keeps for a part, the inputs of the message passing steps above all, is "
    "gone before the next one. The predictions do not change, nor the gradients but for rounding. Costs one more forward "
    "pass and the halos, which grow with the number of parts and the steps. 1: off. First derivatives only, in reverse "
    "mode. Use it with prevent_cse.",
  )
  devices_per_window: PositiveInt = Field(
    default=1,
    description="Devices that share each window, one part of the ocean each, with the surroundings that its predictions depend "
    "on (the halo): meshes that do not fit on one device, and faster updates. The global batch is "
    "local_batch_size times the devices over this number: keep it by taking as many times more nodes. The devices of a "
    "group are consecutive: a divisor of those of a node keeps them on one. The results do not change but for rounding. 1: "
    "every device has its own windows. Not together with gradient_parts.",
  )
  layer_norm_kernel: Literal["xla", "transformer_engine"] = Field(
    default="xla",
    description="What computes the layer normalizations. transformer_engine: the kernels of NVIDIA's Transformer Engine, "
    "faster and with less memory, where the library and an NVIDIA GPU are there (elsewhere xla, with a warning). The "
    "parameters are the same, the values differ by rounding; forward mode and second derivatives need xla.",
  )
  bfloat16: bool = Field(
    default=True,
    description="Run the model in bfloat16. False: in float32, with twice the memory, e.g. for inputs whose daily "
    "changes are below bfloat16's resolution of the normalized values (2^-8 near 1), as those of raw deep salinity.",
  )

  @model_validator(mode="after")
  def check_parts(self) -> "PolicyConfig":
    if self.gradient_parts > 1 and self.devices_per_window > 1:
      raise ValueError("policy.gradient_parts and policy.devices_per_window cannot be used together")
    return self


class NormalizationConfig(BaseModel):
  """How the fields of the training store are normalized for the model, per variable and level."""

  model_config = ConfigDict(extra="forbid")

  scales: DataPath = Field(description="Statistics of the training store (moby-dick compute-scales)")
  residual_scales: DataPath | None = Field(
    default=None,
    description="Statistics whose daily changes normalize the predicted changes, those of another store: two models "
    "trained on different representations of the fields (anomalies, raw fields) then have the same loss. None: `scales`",
  )
  skip_names: list[str] = Field(
    default_factory=list, description="Inputs and forcings passed as they are (static fields, year progress)"
  )
  input_differences: bool = Field(
    default=False,
    description="With several input states: give the last one and, in place of each earlier state, the change from it to "
    "the next, over the root mean square change of the variable and level. Forcings that are inputs too are given as "
    "their change from the last input state",
  )


class NamedOptaxConfig(BaseModel):
  model_config = ConfigDict(extra="allow")
  name: Annotated[str, Field(min_length=1)]


class OptimizerConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  schedule: NamedOptaxConfig
  gradient_transformation: Annotated[list[NamedOptaxConfig], Field(min_length=1)]


class CheckpointConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  save_interval_steps: PositiveInt = Field(
    default=500,
    description="Save after every this many steps, after the last one, and at a preemption (SIGTERM). With "
    "[validation], a multiple of validation.interval_steps, so that every regular checkpoint has a validation loss.",
  )
  keep_latest: PositiveInt = Field(
    default=1,
    description="Keep the latest checkpoints, for resuming (Orbax deletes older ones only after a save is committed).",
  )
  keep_best: NonNegativeInt = Field(
    default=1,
    description="Also keep the checkpoints with the lowest validation loss (with [validation]); the best one becomes "
    "the final model. Without validation, the final model is the latest checkpoint.",
  )
  best_metric: Literal["valid_loss", "rollout_loss"] = Field(
    default="valid_loss",
    description="What ranks the checkpoints: the validation loss of one step, or the mean loss of the rollouts of "
    "[validation.rollout]. Training on several steps can lower the second and raise the first: with valid_loss, the "
    "final model may then be one from before.",
  )
  enable_async_checkpointing: bool = True


class RolloutConfig(BaseModel):
  """Forecasts of several steps during validation, each step from the prediction of the one before."""

  model_config = ConfigDict(extra="forbid")

  steps: PositiveInt = Field(default=10, description="Steps of the model (grain_dataset.target_lead_times each)")
  interval_steps: PositiveInt = Field(
    default=500, description="Compute the rollouts every this many training steps, and after the last one."
  )
  num_samples: PositiveInt = Field(
    default=32,
    description="Rollouts, starting on days evenly spaced over the validation period; rounded up to a multiple of the "
    "global batch size. A window holds steps + 1 days in host memory.",
  )


class ValidationConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  interval_steps: PositiveInt = Field(
    default=250, description="Compute the validation loss every this many steps, and after the last one."
  )
  num_samples: PositiveInt = Field(
    default=128,
    description="Validation windows (after grain_dataset.train_end, up to validation_end), evenly spaced over the "
    "validation period; rounded up to a multiple of the global batch size. The same windows at every validation and in "
    "every run.",
  )
  read_threads: PositiveInt = Field(
    default=1,
    description="Windows read ahead in each process, by as many threads; each holds one window in host memory.",
  )
  rollout: RolloutConfig | None = Field(default=None, description="Also validate on rollouts of several steps")


class CurriculumConfig(BaseModel):
  """The number of autoregressive steps as a function of the training step: 1 until first_step, then 2, and one more every
  `every` training steps, up to up_to."""

  model_config = ConfigDict(extra="forbid")

  first_step: PositiveInt = Field(description="The first training step on 2 autoregressive steps")
  every: PositiveInt = Field(description="Training steps on each number of autoregressive steps")
  up_to: int = Field(ge=2, description="The largest number of autoregressive steps")

  def steps_at(self, training_step: int) -> int:
    if training_step < self.first_step:
      return 1
    return min(2 + (training_step - self.first_step) // self.every, self.up_to)


class TrainingConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  description: str = ""
  license: str = ""
  training_steps: PositiveInt
  autoregressive_steps: PositiveInt | CurriculumConfig = Field(
    default=1,
    description="Steps the model predicts from its own predictions in each training step: the loss is their mean, and its "
    "gradient goes through all of them. Time and data grow in proportion. A number, or a curriculum that raises it during "
    "training.",
  )
  seed: NonNegativeInt
  graph: GraphStoreConfig
  mask: MaskConfig
  # One model today; with more, a union discriminated by `architecture` (pydantic rejects a one-member one).
  model: LeviathanConfig
  task: Task
  normalization: NormalizationConfig
  policy: PolicyConfig = Field(default_factory=PolicyConfig)
  grain_dataset: GrainDatasetConfig
  dataset: StoreConfig
  optimizer: OptimizerConfig
  checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
  validation: ValidationConfig | None = None

  def autoregressive_steps_at(self, training_step: int) -> int:
    steps = self.autoregressive_steps
    return steps.steps_at(training_step) if isinstance(steps, CurriculumConfig) else steps

  @model_validator(mode="after")
  def check_save_interval(self) -> "TrainingConfig":
    if self.validation is not None and self.checkpoints.save_interval_steps % self.validation.interval_steps != 0:
      raise ValueError(
        f"checkpoints.save_interval_steps ({self.checkpoints.save_interval_steps}) must be a multiple of "
        f"validation.interval_steps ({self.validation.interval_steps}): checkpoints are ranked by validation loss."
      )
    return self

  @model_validator(mode="after")
  def check_best_metric(self) -> "TrainingConfig":
    if self.checkpoints.best_metric == "rollout_loss":
      rollout = None if self.validation is None else self.validation.rollout
      if rollout is None:
        raise ValueError("checkpoints.best_metric = 'rollout_loss' needs a [validation.rollout] table")
      if self.checkpoints.save_interval_steps % rollout.interval_steps != 0:
        raise ValueError(
          f"checkpoints.save_interval_steps ({self.checkpoints.save_interval_steps}) must be a multiple of "
          f"validation.rollout.interval_steps ({rollout.interval_steps}): checkpoints are ranked by the loss of the rollouts."
        )
    return self

  @model_validator(mode="after")
  def check_autoregressive_steps(self) -> "TrainingConfig":
    steps = self.autoregressive_steps
    if isinstance(steps, CurriculumConfig):
      end = steps.first_step + (steps.up_to - 1) * steps.every
      if self.training_steps < end:
        raise ValueError(
          f"training_steps ({self.training_steps}) ends before the last phase of autoregressive_steps, at {end}"
        )
    if steps != 1 and self.validation is not None and self.checkpoints.best_metric != "rollout_loss":
      raise ValueError(
        "autoregressive_steps above 1 needs checkpoints.best_metric = 'rollout_loss': the final model would be the best on "
        "one step, maybe one from before the training on several"
      )
    return self
