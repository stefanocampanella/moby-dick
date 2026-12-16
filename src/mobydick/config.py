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
"""Reading the TOML settings of a command, validated by the pydantic models of each package's `config` module."""

import logging
import pathlib
import tomllib
from typing import Any, TypeVar, overload

import click
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


@overload
def read_configs[ModelT: BaseModel](
  path: str | pathlib.Path, schema: type[ModelT], inject: dict[str, Any] | None = None
) -> ModelT: ...


@overload
def read_configs(
  path: str | pathlib.Path, schema: None = None, inject: dict[str, Any] | None = None
) -> dict[str, Any]: ...


def read_configs[ModelT: BaseModel](
  path: str | pathlib.Path, schema: type[ModelT] | None = None, inject: dict[str, Any] | None = None
) -> ModelT | dict[str, Any]:
  """Read local TOML, apply shallow overrides, and optionally validate a schema."""
  logger.info(f"Reading configs from {path}")
  try:
    with pathlib.Path(path).open("rb") as file:
      configs = tomllib.load(file)
    if inject is not None:
      configs.update(inject)
    return schema.model_validate(configs) if schema is not None else configs
  except (OSError, tomllib.TOMLDecodeError, ValidationError) as error:
    raise click.ClickException(f"Invalid configuration in {path}:\n{error}") from error
