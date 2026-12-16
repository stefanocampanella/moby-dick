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
"""Tests of the compile-time memory and cost report (mobydick.training.memory)."""

import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from mobydick.training import memory


def test_memory_usage_summary():
  """The total is temporaries plus arguments plus outputs, minus what outputs share with (donated) arguments."""
  stats = SimpleNamespace(
    argument_size_in_bytes=100,
    output_size_in_bytes=20,
    temp_size_in_bytes=1000,
    alias_size_in_bytes=20,
    host_temp_size_in_bytes=7,
  )
  assert memory.memory_usage_summary(stats) == {
    "argument_size": 100,
    "output_size": 20,
    "temp_size": 1000,
    "host_temp_size": 7,
    "total_size": 1100,
  }


def test_run_analysis_and_report(caplog):
  """The memory XLA plans for a compiled function and its cost are logged."""
  compiled = jax.jit(lambda x: (x @ x).sum()).lower(jnp.ones((64, 64))).compile()
  with caplog.at_level(logging.INFO, logger=memory.__name__):
    memory.run_analysis_and_report(compiled)
  messages = " ".join(record.getMessage() for record in caplog.records)
  assert "Memory usage:" in messages and "Cost:" in messages
