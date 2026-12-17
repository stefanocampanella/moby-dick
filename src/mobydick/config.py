# SPDX-FileCopyrightText: 2025 Stefano Campanella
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
"""Reading the TOML settings of a command, validated by the pydantic models of each package's `config` module.

Paths of inputs in the settings (`DataPath`) are relative to the data directory: `moby-dick --data-dir DIR`, or else
the environment variable MOBYDICK_DATA_DIR, or else the current directory. Absolute paths and URLs are used as they
are. Paths
given as command arguments (settings files, outputs) are relative to the current directory, as usual.
"""

import logging
import os
import pathlib
import tomllib
from typing import Annotated, Any, TypeVar, overload

import click
from pydantic import AfterValidator, BaseModel, ValidationError, ValidationInfo

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)

DATA_DIR_ENVVAR = "MOBYDICK_DATA_DIR"
# Where the moby-dick group keeps --data-dir for its commands (click shares `meta` with every subcontext).
DATA_DIR_KEY = "mobydick.data_dir"


def get_data_dir() -> pathlib.Path:
  """The data directory, absolute: --data-dir of the moby-dick group, or else MOBYDICK_DATA_DIR (for a command run
  without the group), or else the current directory."""
  context = click.get_current_context(silent=True)
  if context is not None and DATA_DIR_KEY in context.meta:
    return pathlib.Path(context.meta[DATA_DIR_KEY]).absolute()
  return pathlib.Path(os.environ.get(DATA_DIR_ENVVAR, ".")).absolute()


def _resolve_data_path(value: str, info: ValidationInfo) -> str:
  # Without a data directory in the validation context (settings validated by hand), the path stays as it is; so does
  # a URL (s3://..., read by xarray through fsspec), which pathlib would take for a relative path.
  data_dir = (info.context or {}).get("data_dir")
  return value if data_dir is None or "://" in value else str(pathlib.Path(data_dir, value))


DataPath = Annotated[str, AfterValidator(_resolve_data_path)]
"""The path of an input in the settings, relative to the data directory unless absolute or a URL; validated by
`read_configs`, it holds the joined path."""


@overload
def read_configs[ModelT: BaseModel](path: str | pathlib.Path, schema: type[ModelT]) -> ModelT: ...


@overload
def read_configs(path: str | pathlib.Path, schema: None = None) -> dict[str, Any]: ...


def read_configs[ModelT: BaseModel](
  path: str | pathlib.Path, schema: type[ModelT] | None = None
) -> ModelT | dict[str, Any]:
  """Read local TOML and validate it against a schema if given, its `DataPath`s joined to the data directory."""
  logger.info(f"Reading configs from {path}")
  try:
    with pathlib.Path(path).open("rb") as file:
      configs = tomllib.load(file)
    if schema is None:
      return configs
    data_dir = get_data_dir()
    logger.info(f"Paths in the settings are relative to the data directory {data_dir}")
    return schema.model_validate(configs, context={"data_dir": data_dir})
  except (OSError, tomllib.TOMLDecodeError, ValidationError) as error:
    raise click.ClickException(f"Invalid configuration in {path}:\n{error}") from error
