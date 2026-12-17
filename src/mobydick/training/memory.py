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
"""The XLA memory and cost analysis of a compiled step, logged before training starts (it predicts GPU OOM)."""

import logging

import humanize
import jax

logger = logging.getLogger(__name__)


def memory_usage_summary(compiled_stats):
  summary = {}
  summary["argument_size"] = compiled_stats.argument_size_in_bytes
  summary["output_size"] = compiled_stats.output_size_in_bytes
  summary["temp_size"] = compiled_stats.temp_size_in_bytes
  # Pinned host memory for offloaded activations.
  summary["host_temp_size"] = getattr(compiled_stats, "host_temp_size_in_bytes", 0)
  summary["total_size"] = (
    compiled_stats.temp_size_in_bytes
    + compiled_stats.argument_size_in_bytes
    + compiled_stats.output_size_in_bytes
    - compiled_stats.alias_size_in_bytes
  )
  return summary


def run_analysis_and_report(func_aot):
  memory_analysis = func_aot.memory_analysis()
  cost_analysis = func_aot.cost_analysis()

  if memory_analysis is not None:
    summary = jax.tree_util.tree_map(
      lambda x: humanize.naturalsize(x, binary=True), memory_usage_summary(memory_analysis)
    )
    logger.info(f"Memory usage: {summary}")
  else:
    logger.info("Memory usage: unknown")

  if isinstance(cost_analysis, list):
    cost_analysis = cost_analysis[0] if cost_analysis else None
  if cost_analysis is not None and "flops" in cost_analysis:
    logger.info(f"Cost: {cost_analysis['flops'] * 1e-12} TFLOPs")
  else:
    logger.info("Cost: unknown")
