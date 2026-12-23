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
"""Validated settings of the data: the commands that prepare them (moby-dick download, compute-mask,
compute-climatology, standardize, compute-tendency-std) and the sections of a training config the data pipeline reads (dataset, grain_dataset, tendency_std; the task is
`mobydick.task.Task`)."""

import datetime
from typing import Any, Literal

from pydantic import (
  BaseModel,
  ConfigDict,
  Field,
  NonNegativeInt,
  PositiveFloat,
  PositiveInt,
  model_validator,
)

from mobydick.config import DataPath
from mobydick.task import Duration


class CompressorConfig(BaseModel):
  """Blosc settings of all variables."""

  model_config = ConfigDict(extra="forbid")

  cname: Literal["lz4", "lz4hc", "blosclz", "snappy", "zlib", "zstd"] = "lz4"
  clevel: int = Field(default=1, ge=0, le=9)
  shuffle: Literal["noshuffle", "shuffle", "bitshuffle"] = "shuffle"


class ToaConfig(BaseModel):
  """Top-of-atmosphere incident solar radiation, a forcing computed from the time and grid (not read): the sum over the
  day after each timestamp (the window of the daily sums stamped at 00:00), divided by `scale`."""

  model_config = ConfigDict(extra="forbid")

  name: str = Field(default="toa_incident_solar_radiation", description="Name of the variable")
  scale: PositiveFloat = Field(
    default=1361.0 * 86400.0,
    description="J m-2 per unit: the default, the daily sum of the reference total solar irradiance (1361 W m-2), "
    "gives values in [0, 0.45]",
  )


class DownloadConfig(BaseModel):
  """Settings of the local copy of the dataset, a Zarr v3 store of one chunk per timestep and depth level, sharded
  along time."""

  model_config = ConfigDict(extra="forbid")

  time_shard: PositiveInt = Field(default=256, description="Timesteps per shard of variables without depth")
  depth_time_shard: PositiveInt = Field(default=8, description="Timesteps per shard of variables with depth")
  compressor: CompressorConfig = Field(default_factory=CompressorConfig)
  num_workers: PositiveInt = Field(default=8, description="Dask threads, each holding a few GB (one shard per array)")
  io_threads: PositiveInt = Field(
    default=16,
    description="TensorStore concurrency of file I/O, S3 requests, decoding and encoding",
  )
  s3_region: str | None = Field(
    default="eu-south-1",
    description="Region of the inputs on S3, which are read anonymously (None: from the environment)",
  )
  period: tuple[datetime.date, datetime.date] | None = Field(
    default=None, description="Days of the dataset to copy (inclusive). None: all of them"
  )
  variables: list[str] | None = Field(
    default=None, description="Variables of the dataset to copy (with their coordinates). None: all of them"
  )

  @model_validator(mode="after")
  def check_period(self):
    if self.period is not None and self.period[0] > self.period[1]:
      raise ValueError("period must start before it ends")
    return self


class StandardizeConfig(BaseModel):
  """Settings of the standardized store, a Zarr v3 store of one chunk per timestep and depth level, sharded along
  time."""

  model_config = ConfigDict(extra="forbid")

  time_shard: PositiveInt = Field(default=256, description="Timesteps per shard of variables without depth")
  depth_time_shard: PositiveInt = Field(default=8, description="Timesteps per shard of variables with depth")
  compressor: CompressorConfig = Field(default_factory=CompressorConfig)
  num_workers: PositiveInt = Field(default=8, description="Dask threads, each holding a few GB (one shard per array)")
  io_threads: PositiveInt = Field(
    default=16,
    description="TensorStore concurrency of file I/O, S3 requests, decoding and encoding",
  )
  s3_region: str | None = Field(
    default="eu-south-1",
    description="Region of the inputs on S3, which are read anonymously (None: from the environment)",
  )
  climatology_group: str = Field(default="climatology", description="Group of the statistics repository")
  anomaly_std_group: str = Field(default="anomaly_std", description="Group of the statistics repository")
  probability_group: str = Field(default="probability", description="Group of the statistics repository")
  period: tuple[datetime.date, datetime.date] | None = Field(
    default=None, description="Days of the dataset to standardize (inclusive). None: all of them"
  )
  variables: list[str] | None = Field(
    default=None, description="Variables of the dataset to write (with their coordinates). None: all of them"
  )
  masks: dict[str, list[str]] = Field(
    default_factory=dict,
    description="Static mask variable (e.g. a sea fraction) -> variables it masks: the mask is where it is positive, "
    "values outside it are 0. A mask with depth masks variables without depth by its first level. Variables without a "
    "mask must be finite everywhere",
  )
  unnormalized: list[str] = Field(
    default_factory=list,
    description="Static variables written as they are, not min-max normalized (e.g. a sea fraction, cell areas and "
    "volumes, used as weights)",
  )
  hurdle: dict[str, PositiveFloat] = Field(
    default_factory=dict,
    description="Variable -> wet threshold, that of its statistics (computed over the days at or above it; at most one "
    "variable): written as `<name>_wet`, 1 on those days minus their probability (`wet_day_probability`), and `<name>`, "
    "the normal score of the excess over the threshold under a Gamma distribution with the statistics' mean and "
    "standard deviation, 0 on the other days",
  )
  wet_day_probability: str = Field(
    default="wet_day", description="Variable of the probability group: the probability of a wet day (`hurdle`)"
  )
  zero_below_climatology: dict[str, float] = Field(
    default_factory=dict,
    description="Variable -> value: z-scores are 0 where the climatology is below it (e.g. shortwave radiation at "
    "night, where the values and their anomaly_std are numerical noise)",
  )
  toa: ToaConfig | None = Field(
    default=None, description="Write the top-of-atmosphere incident solar radiation (None: not written)"
  )
  equal_tolerance: PositiveFloat = Field(
    default=4.0,
    description="Values within this many float32 epsilons (relative to the larger magnitude) of the climatology "
    "have a z-score of 0, whatever the anomaly_std",
  )

  @model_validator(mode="after")
  def check_masks(self):
    masked = [name for names in self.masks.values() for name in names]
    if len(masked) != len(set(masked)):
      raise ValueError("a variable is listed under more than one mask")
    if overlap := set(masked) & set(self.masks):
      raise ValueError(f"masks cannot mask each other: {sorted(overlap)}")
    needed = {*self.masks, *masked, *self.unnormalized, *self.hurdle, *self.zero_below_climatology}
    if self.variables is not None and (missing := sorted(needed - set(self.variables))):
      raise ValueError(f"the variables of the masks and the encodings must be among the variables: {missing}")
    if len(self.hurdle) > 1:
      raise ValueError("hurdle: at most one variable (the statistics have one wet-day probability)")
    if both := sorted(set(self.hurdle) & ({*self.unnormalized, *self.zero_below_climatology})):
      raise ValueError(f"hurdle variables are neither unnormalized nor in zero_below_climatology: {both}")
    if self.period is not None and self.period[0] > self.period[1]:
      raise ValueError("period must start before it ends")
    return self


class TendencyStdConfig(BaseModel):
  """Settings of the standard deviation of the one-step differences of the standardized anomalies."""

  model_config = ConfigDict(extra="forbid")

  variables: list[str] | None = Field(default=None, description="Time-dependent variables; all of them if omitted")
  period: tuple[datetime.date, datetime.date] | None = Field(
    default=None,
    description="Days whose one-step differences are used (inclusive; e.g. the training years, so that the held-out "
    "days do not enter the residual scales). None: the whole store",
  )
  time_chunk: PositiveInt = Field(default=256, description="Timesteps per Dask chunk (of one depth level)")
  compressor: CompressorConfig = Field(default_factory=CompressorConfig)
  zarr_format: Literal[2, 3] = 2
  num_workers: PositiveInt = Field(default=8, description="Dask threads")
  io_threads: PositiveInt = Field(default=16, description="TensorStore concurrency of file I/O, S3 requests, decoding")
  attrs: dict[str, str] = Field(default_factory=dict, description="Global attributes of the output")

  @model_validator(mode="after")
  def check_period(self):
    if self.period is not None and self.period[0] > self.period[1]:
      raise ValueError("period must start before it ends")
    return self


class MaskConfig(BaseModel):
  """Settings of the boolean mask of the grid."""

  model_config = ConfigDict(extra="forbid")

  name: str = Field(default="seafrac", description="Mask variable of the dataset: the mask is where it is positive")
  level: NonNegativeInt = Field(default=0, description="Zero-based position along depth, as in task.levels")
  io_threads: PositiveInt = Field(default=16, description="TensorStore concurrency of file I/O and decoding")


class PrecipitationConfig(BaseModel):
  """Settings of the climatology of precipitation: a wet-day probability and a mean logarithm of the amount on wet days,
  per day of the year."""

  model_config = ConfigDict(extra="forbid")

  variable: str = Field(default="tp", description="Precipitation, in the dataset")
  threshold: PositiveFloat = Field(default=0.001, description="Smallest amount of a wet day, in its units (1 mm)")
  window: PositiveInt = Field(default=29, description="Days of the year averaged around each one (odd)")
  window_scale: PositiveFloat = Field(default=7.0, description="Standard deviation of the window's Gaussian, in days")
  prior_days: PositiveFloat = Field(
    default=2.0,
    description="Weight, in wet days, of the yearly mean in that of each day of the year, and of the global mean in the "
    "yearly one: what cells with few wet days, or none, fall back on",
  )

  @model_validator(mode="after")
  def check_window(self):
    if self.window % 2 == 0 or self.window > 365:
      raise ValueError("window must be odd and at most 365")
    return self


class ClimatologyConfig(BaseModel):
  """Settings of the climatology: a constant, a linear trend and annual harmonics fitted at each cell."""

  model_config = ConfigDict(extra="forbid")

  period: tuple[datetime.date, datetime.date] | None = Field(
    default=None, description="Days fitted (inclusive; e.g. the training years). None: all of the dataset"
  )
  harmonics: NonNegativeInt = Field(default=4, description="Annual harmonics of the seasonal cycle (0: none)")
  trend: list[str] = Field(default_factory=list, description="Variables with a linear trend")
  precipitation: PrecipitationConfig | None = Field(
    default=None, description="Precipitation has other statistics; None: it is fitted as the other variables"
  )
  num_workers: PositiveInt = Field(default=8, description="Levels fitted at the same time, each with a block of days")
  io_threads: PositiveInt = Field(default=16, description="TensorStore concurrency of file I/O and decoding")

  @model_validator(mode="after")
  def check_settings(self):
    if self.period is not None and self.period[0] > self.period[1]:
      raise ValueError("period must start before it ends")
    if self.precipitation is not None and self.precipitation.variable in self.trend:
      raise ValueError(f"{self.precipitation.variable} is the precipitation variable: it has no trend")
    return self


class ReadConfig(BaseModel):
  """Options forwarded to xarray.open_dataset, including backend-specific keywords."""

  model_config = ConfigDict(extra="allow")
  engine: str | None = None
  chunks: int | str | dict[str, int] | None = None
  cache: bool | None = None
  decode_cf: bool | None = None
  mask_and_scale: bool | dict[str, bool] | None = None
  decode_times: bool | dict[str, bool] | None = None
  decode_timedelta: bool | dict[str, bool] | None = None
  use_cftime: bool | None = None
  concat_characters: bool | dict[str, bool] | None = None
  decode_coords: bool | str | None = None
  drop_variables: str | list[str] | None = None
  inline_array: bool = False
  chunked_array_type: str | None = None
  from_array_kwargs: dict[str, Any] = Field(default_factory=dict)
  backend_kwargs: dict[str, Any] = Field(default_factory=dict)
  create_default_indexes: bool = True

  @model_validator(mode="after")
  def reject_path(self):
    if "filename_or_obj" in (self.model_extra or {}):
      raise ValueError("filename_or_obj must be specified using the source's path")
    return self


def source_read() -> ReadConfig:
  return ReadConfig(engine="zarr", chunks=None)


class SourceConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  path: DataPath
  read: ReadConfig = Field(default_factory=source_read)

  @model_validator(mode="before")
  @classmethod
  def read_defaults(cls, values):
    if isinstance(values, dict) and isinstance(values.get("read"), dict):
      defaults = source_read().model_dump(exclude_unset=True)
      return {**values, "read": {**defaults, **values["read"]}}
    return values


class StoreConfig(BaseModel):
  """A standardized anomaly store written by moby-dick standardize, read with TensorStore."""

  model_config = ConfigDict(extra="forbid")

  path: DataPath
  io_threads: PositiveInt = Field(
    default=16, description="TensorStore concurrency of file I/O and decoding, per process (Grain worker)"
  )


class PerformanceConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  ram_budget_mb: PositiveInt | None = None
  max_workers: NonNegativeInt | None = None
  max_buffer_size: PositiveInt | None = None
  samples_to_check: PositiveInt | None = None


class GrainDatasetConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  target_lead_times: Duration
  train_end: datetime.date = Field(description="Last day of the training windows (inclusive)")
  validation_end: datetime.date | None = Field(
    default=None,
    description="Last day of the validation windows, which start after train_end (inclusive); the days after it are "
    "held out for testing. None: validation runs to the end of the store",
  )
  local_batch_size: PositiveInt = Field(default=1, description="Samples per local device")
  pick_performance_config: PerformanceConfig | None = None

  @model_validator(mode="after")
  def check_split(self):
    if self.validation_end is not None and self.validation_end <= self.train_end:
      raise ValueError("validation_end must be after train_end")
    return self
