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
"""Summary tables of the statistics, printed to stdout (rich).

Each function reads the results of `cli.compute` (the JSON content) and builds one table; the JSON holds the same
values, with their descriptions.
"""

import json
import logging
import math
import pathlib
from typing import Any

from rich.console import Console
from rich.table import Table

from mobydick.graph_statistics.config import GraphStatisticsConfig
from mobydick.graph_statistics.geometry import TRIANGLE_QUALITY
from mobydick.graph_statistics.quantities import SUMMARY_KEYS
from mobydick.graphs.model_graphs import ModelGraphs

logger = logging.getLogger(__name__)


def _format(value: Any) -> str:
  """Integers with thousands separators, floats with 4 significant digits, missing values as "-"."""
  if value is None:
    return "-"
  if isinstance(value, bool):
    return "yes" if value else "no"
  if isinstance(value, int):
    return f"{value:,}"
  if isinstance(value, float):
    return f"{value:.4g}"
  return str(value)


def _table(title: str, columns: list[str], left: int = 1) -> Table:
  """A table whose first `left` columns are labels (left-aligned) and the others numbers (right-aligned)."""
  table = Table(title=title, title_justify="left")
  for i, column in enumerate(columns):
    table.add_column(column, justify="left" if i < left else "right")
  return table


def summary_table(title: str, rows: list[tuple[str, dict[str, Any]]]) -> Table:
  """One row per summary (`quantities.summarize`): label, mean, std, min, quartiles, max."""
  table = _table(title, ["", *SUMMARY_KEYS])
  for label, summary in rows:
    table.add_row(label, *(_format(summary[key]) for key in SUMMARY_KEYS))
  return table


def graphs_table(graphs: dict[str, Any]) -> Table:
  """Node and edge counts of every graph; edges per receiver is the mean in-degree (below 3 for a decoder that leaves
  nodes too far from the mesh out)."""
  table = _table("Graphs", ["graph", "kind", "senders", "receivers", "edges", "edges per receiver"], left=2)
  for name, stats in graphs.items():
    if stats["kind"] == "processor":
      senders = receivers = stats["nodes"]["value"]
    else:
      senders, receivers = stats["sender_nodes"]["value"], stats["receiver_nodes"]["value"]
    edges = stats["edges"]["value"]
    per_receiver = f"{edges / receivers:.2f}" if receivers else "-"
    table.add_row(name, stats["kind"], _format(senders), _format(receivers), _format(edges), per_receiver)
  return table


def degrees_table(graphs: dict[str, Any]) -> Table:
  """Degree summaries of the encoders (senders and receivers) and processors."""
  rows = []
  for name, stats in graphs.items():
    for key in ("sender_out_degree", "receiver_in_degree", "out_degree"):
      if key in stats:
        rows.append((f"{name} {key.replace('_', ' ')}", stats[key]))
  return summary_table("Degrees", rows)


def processors_table(graphs: dict[str, Any]) -> Table:
  """Structure of each processor, with the path metrics of its largest component ("≥": a lower bound)."""
  columns = ["graph", "density", "one-way edges", "components", "isolated", "nodes", "diameter", "sources"]
  table = _table("Processors (largest component)", [*columns, "path mean", "path p50", "path max"])
  for name, stats in graphs.items():
    if stats["kind"] != "processor":
      continue
    structure = [
      _format(stats[key]["value"])
      for key in ("density", "edges_without_reverse", "connected_components", "isolated_nodes")
    ]
    largest = stats["largest_component"]
    if "diameter" not in largest:  # No component of more than one node: no paths.
      table.add_row(name, *structure, *("-",) * 6)
      continue
    path = largest["shortest_path_length"]
    bound = "" if largest["diameter_exact"]["value"] else " (≥)"
    table.add_row(
      name,
      *structure,
      _format(largest["nodes"]["value"]),
      f"{largest['diameter']['value']}{bound}",
      _format(largest["sources"]["value"]),
      *(_format(path[key]) for key in ("mean", "p50", "max")),
    )
  return table


def squashed_table(entry: dict[str, Any]) -> Table:
  """The squashed grid-to-grid graph: estimated edges, degrees (other grid nodes reached by a sender / reaching a
  receiver) and horizon (geodesic edge lengths), with the mean distance per sender and per receiver."""
  steps = ", ".join(str(s) for s in entry["message_passing_steps"]["value"])
  table = _table(f"Squashed grid-to-grid graph, {steps} steps (self-loops left out)", ["quantity", "value"])
  table.add_row(
    "grid nodes (sampled)", f"{_format(entry['nodes']['value'])} ({_format(entry['sampled_nodes']['value'])})"
  )
  table.add_row("edges (estimated)", _format(entry["edges"]["value"]))
  table.add_row("density", _format(entry["density"]["value"]))
  table.add_row("senders without edges", f"{entry['senders_without_edges']['percent']:.2f} %")
  table.add_row("receivers without edges", f"{entry['receivers_without_edges']['percent']:.2f} %")
  rows = [
    ("out-degree (domain of influence)", entry["out_degree"]),
    ("in-degree (receptive field)", entry["in_degree"]),
    ("horizon: edge lengths (km)", entry["horizon_km"]),
    ("mean distance per sender (km)", entry["sender_mean_distance_km"]),
    ("mean distance per receiver (km)", entry["receiver_mean_distance_km"]),
  ]
  summaries = summary_table("Squashed graph: degrees and distances", rows)
  grid = Table.grid()
  grid.add_row(table)
  grid.add_row(summaries)
  return grid


def basins_table(entries: list[dict[str, Any]], steps: list[int]) -> Table:
  """Connectivity of each basin and its nearby ocean in the squashed graph: the shares of the nodes of each region
  whose input reaches the other, and the fewest steps that link them."""
  columns = ["basin", "ocean", "basin nodes", "ocean nodes", "basin → ocean", "ocean → basin"]
  columns += ["steps basin → ocean", "steps ocean → basin"]
  title = (
    f"Basin connectivity, squashed graph with {', '.join(map(str, steps))} steps (shares of the nodes whose input "
    "reaches the other region; fewest steps: on every mesh)"
  )
  table = _table(title, columns, left=2)
  for entry in entries:
    shares = [entry[key]["percent"] for key in ("basin_nodes_reaching_ocean", "ocean_nodes_reaching_basin")]
    table.add_row(
      entry["basin"],
      entry["ocean"],
      _format(entry["basin_nodes"]["value"]),
      _format(entry["ocean_nodes"]["value"]),
      *("-" if share is None or math.isnan(share) else f"{share:.1f} %" for share in shares),
      _format(entry["steps_basin_to_ocean"]["value"]),
      _format(entry["steps_ocean_to_basin"]["value"]),
    )
  return table


def coverage_table(coverage: list[dict[str, Any]], graphs: dict[str, Any]) -> Table:
  """Percentages of the nodes of each level connected to the other level, with the number of nodes left out."""
  keys = ["lower_in_encoder", "lower_in_decoder", "lower_in_both", "upper_in_encoder", "upper_in_decoder"]
  keys.append("upper_in_either")
  title = "Coverage (nodes connected to the other level; without: their number)"
  table = _table(title, ["lower", "upper", *(key.replace("_", " ") for key in keys)], left=2)
  for entry in coverage:
    # The sizes of the two levels are those of their encoder's node sets.
    encoder = graphs[f"{entry['lower']}_to_{entry['upper']}"]
    sizes = {"lower": encoder["sender_nodes"]["value"], "upper": encoder["receiver_nodes"]["value"]}
    cells = []
    for key in keys:
      size = sizes[key.split("_")[0]]
      cells.append(f"{entry[key]['percent']:.2f} % ({size - entry[key]['count']:,} without)")
    table.add_row(entry["lower"], entry["upper"], *cells)
  return table


def quality_shares_table(name: str, triangles: dict[str, Any]) -> Table:
  """Faces beyond the quality thresholds (percentages of all faces)."""
  table = _table(f"Poor triangles of {name}", ["", "faces", "% of all faces"])
  for key, entry in triangles["thresholds"].items():
    if key != "description":
      table.add_row(entry["description"], _format(entry["count"]), _format(entry["percent"]))
  return table


def poor_locations_table(name: str, triangles: dict[str, Any]) -> Table:
  """Where the poor faces are (percentages of the poor faces, not of all faces)."""
  table = _table(f"Where the poor triangles of {name} are", ["", "faces", "% of the poor faces"])
  for key, entry in triangles["poor_faces"].items():
    if key != "description":
      table.add_row(key.replace("_", " "), _format(entry["count"]), _format(entry["percent"]))
  return table


def quality_targets_table(graphs: dict[str, Any]) -> Table:
  """Pass or fail of every quality target, one row per processor mesh and target."""
  table = _table("Quality targets", ["mesh", "target", "value", "required", "passed"], left=2)
  for name, stats in graphs.items():
    if stats["kind"] != "processor":
      continue
    targets = stats["triangles"]["targets"]
    for key, entry in targets.items():
      if key in ("description", "passed"):
        continue
      required = f"{entry['comparison']} {_format(entry['target'])}"
      table.add_row(name, entry["description"], _format(entry["value"]), required, _format(entry["passed"]))
  return table


def print_summary(results: dict[str, Any], console: Console) -> None:
  """All tables: graphs, edge lengths, degrees, processors, coverage, squashed graph, basin connectivity, then the
  triangle quality and the poor triangles of each processor, and the quality targets."""
  graphs = results["graphs"]
  console.print(graphs_table(graphs))
  console.print(summary_table("Edge lengths (km)", [(name, stats["edge_length_km"]) for name, stats in graphs.items()]))
  console.print(degrees_table(graphs))
  console.print(processors_table(graphs))
  console.print(coverage_table(results["coverage"], graphs))
  console.print(squashed_table(results["squashed"]))
  if results["basin_connections"]:
    console.print(basins_table(results["basin_connections"], results["squashed"]["message_passing_steps"]["value"]))
  for name, stats in graphs.items():
    if stats["kind"] == "processor":
      triangles = stats["triangles"]
      faces, inverted = _format(triangles["faces"]["value"]), _format(triangles["inverted"]["value"])
      title = f"Triangle quality of {name} ({faces} faces, {inverted} inverted)"
      console.print(summary_table(title, [(key, triangles[key]) for key in TRIANGLE_QUALITY]))
      console.print(quality_shares_table(name, triangles))
      console.print(poor_locations_table(name, triangles))
  console.print(quality_targets_table(graphs))


def finite_or_null(value: Any) -> Any:
  """`value` with NaN and infinite floats replaced by None (null in JSON, which has no NaN or Infinity): e.g. the
  summary of no values, or the aspect ratio of a degenerate triangle."""
  if isinstance(value, dict):
    return {key: finite_or_null(item) for key, item in value.items()}
  if isinstance(value, list | tuple):
    return [finite_or_null(item) for item in value]
  if isinstance(value, float) and not math.isfinite(value):
    return None
  return value


def write_json(
  path: pathlib.Path,
  results: dict[str, Any],
  config: GraphStatisticsConfig,
  regions_path: pathlib.Path,
  model_graphs: ModelGraphs,
) -> None:
  """Write the results, with the settings, the regions file and the graph settings of the graph store, to `path`."""
  path.parent.mkdir(parents=True, exist_ok=True)
  output = {
    "settings": config.model_dump(mode="json"),
    "regions_file": str(regions_path),
    "radius_query_fraction_edge_length": model_graphs.radius_query_fraction_edge_length,
    "decoder_circumradius_factor": model_graphs.decoder_circumradius_factor,
  }
  path.write_text(json.dumps(finite_or_null({**output, **results}), indent=1, allow_nan=False))
  logger.info(f"Wrote {path}")
