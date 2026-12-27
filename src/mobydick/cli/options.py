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
"""Options and logging shared by the commands."""

import logging

import click

LOG_LEVEL_OPTION = click.option(
  "--log-level",
  default="info",
  type=click.Choice(["debug", "info", "warning", "error", "critical"], case_sensitive=False),
  show_default=True,
  help="Logging level.",
)

SET_OPTION = click.option(
  "--set",
  "overrides",
  metavar="KEY=VALUE",
  multiple=True,
  help="Override a setting of the TOML file (repeatable): a dotted key and a TOML value, e.g. model.gnn_msg_steps=8.",
)


def configure_logging(log_level: str) -> None:
  """Configure the root logger of a command: one format for all commands."""
  # force=True: imported packages configure the root logger too, and would otherwise keep their handlers.
  logging.basicConfig(
    format="%(levelname)s - %(asctime)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    level=log_level.upper(),
    force=True,
  )
