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
"""Validated settings of the data: the downloader (moby-dick download, download-mask, compute-tendency-std) and the
sections of a training config the data pipeline reads (task, dataset, grain_dataset, tendency_std)."""

import datetime
import warnings
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import (
  AfterValidator,
  BaseModel,
  ConfigDict,
  Field,
  NonNegativeInt,
  PositiveFloat,
  PositiveInt,
  model_validator,
)

from mobydick.config import DataPath


class CompressorConfig(BaseModel):
  """Blosc settings of all variables."""

  model_config = ConfigDict(extra="forbid")

  cname: Literal["lz4", "lz4hc", "blosclz", "snappy", "zlib", "zstd"] = "lz4"
  clevel: int = Field(default=1, ge=0, le=9)
  shuffle: Literal["noshuffle", "shuffle", "bitshuffle"] = "shuffle"


class DownloadConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  zarr_format: Literal[2, 3] = 2
  time_shard: PositiveInt = Field(default=256, description="Zarr v3: timesteps per shard of variables without depth")
  depth_time_shard: PositiveInt = Field(default=8, description="Zarr v3: timesteps per shard of variables with depth")
  subchunk_order: Literal["lexicographic", "colexicographic"] = Field(
    default="lexicographic",
    description="Zarr v3: order of the chunks within a shard (by time, then depth, or by depth, then time)",
  )
  compressor: CompressorConfig = Field(default_factory=CompressorConfig)
  num_workers: PositiveInt = Field(default=8, description="Dask threads, each holding a few GB (one shard per array)")
  io_threads: PositiveInt = Field(
    default=16,
    description="TensorStore concurrency of file I/O, S3 requests, decoding and encoding",
  )
  masks: dict[str, list[str]] = Field(
    default_factory=dict,
    description="Static mask variable -> variables it masks: values outside the mask are 0. A mask with depth masks "
    "variables without depth by its first level. Variables without a mask must be finite everywhere",
  )
  static_variables: list[str] = Field(
    default_factory=list,
    description="Time-dependent variables that are static in fact: their first timestep is min-max normalized, "
    "without climatology or anomaly_std",
  )
  equal_tolerance: PositiveFloat = Field(
    default=4.0,
    description="Values within this many float32 epsilons (relative to the larger magnitude) of the climatology "
    "have a z-score of 0, whatever the anomaly_std",
  )
  reference_period: tuple[datetime.date, datetime.date] | None = Field(
    default=None,
    description="Period of the climatology and anomaly_std (inclusive): outside it, z-scores are capped at the largest "
    "absolute value inside it (per variable and level). None: all timesteps are inside",
  )

  @model_validator(mode="after")
  def check_v3_settings(self):
    if self.zarr_format == 2 and self.subchunk_order != "lexicographic":
      raise ValueError("subchunk_order requires zarr_format = 3")
    return self

  @model_validator(mode="after")
  def check_masks(self):
    masked = [name for names in self.masks.values() for name in names]
    if len(masked) != len(set(masked)):
      raise ValueError("a variable is listed under more than one mask")
    if overlap := set(masked) & set(self.masks):
      raise ValueError(f"masks cannot mask each other: {sorted(overlap)}")
    if self.reference_period is not None and self.reference_period[0] > self.reference_period[1]:
      raise ValueError("reference_period must start before it ends")
    return self


class TendencyStdConfig(BaseModel):
  """Settings of the standard deviation of the one-step differences of the standardized anomalies."""

  model_config = ConfigDict(extra="forbid")

  variables: list[str] | None = Field(default=None, description="Time-dependent variables; all of them if omitted")
  zero_inflated: list[str] = Field(
    default_factory=list,
    description="Variables whose differences are mostly zero (e.g. sea ice): the standard deviation of the non-zero "
    "differences only (0 if there are none)",
  )
  time_chunk: PositiveInt = Field(default=256, description="Timesteps per Dask chunk (of one depth level)")
  compressor: CompressorConfig = Field(default_factory=CompressorConfig)
  zarr_format: Literal[2, 3] = 2
  num_workers: PositiveInt = Field(default=8, description="Dask threads")
  io_threads: PositiveInt = Field(default=16, description="TensorStore concurrency of file I/O, S3 requests, decoding")
  attrs: dict[str, str] = Field(default_factory=dict, description="Global attributes of the output")


class MaskDownloadConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  name: str = Field(default="glorys_mask", description="Mask variable of the dataset")
  level: NonNegativeInt = Field(default=0, description="Zero-based position along depth, as in task.levels")
  zarr_format: Literal[2, 3] = 2


def _check_duration(value: str) -> str:
  # Deprecated units (e.g. "d" for days, an error in pandas 4) are rejected now rather than when the first sample is read.
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    try:
      pd.Timedelta(value)
    except (ValueError, Warning) as error:
      raise ValueError(f"{value!r} is not a valid duration (e.g. '1D', '24h'): {error}") from error
  return value


# A pandas duration, e.g. "1D" or "24h".
Duration = Annotated[str, AfterValidator(_check_duration)]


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


class LevelSliceConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  start: Annotated[int, Field(strict=True, ge=0)] | None = None
  stop: Annotated[int, Field(strict=True, ge=0)] | None = None
  step: Annotated[int, Field(strict=True, gt=0)] = 1

  @model_validator(mode="after")
  def check_bounds(self):
    if self.start is not None and self.stop is not None and self.start > self.stop:
      raise ValueError("level slice start must not exceed stop")
    return self


Levels = tuple[NonNegativeInt, ...] | Literal["all"] | LevelSliceConfig


class TaskConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  input_variables: tuple[str, ...]
  target_variables: tuple[str, ...]
  forcing_variables: tuple[str, ...]
  levels: Levels
  input_duration: Duration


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
  """A standardized anomaly store written by moby-dick download, read with TensorStore."""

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
  split_date: str
  local_batch_size: PositiveInt = Field(default=1, description="Samples per local device")
  pick_performance_config: PerformanceConfig | None = None
