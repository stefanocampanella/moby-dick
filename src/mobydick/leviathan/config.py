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
"""Validated settings of the Leviathan model (the `[model]` section of a training config), frozen: the model is built
from them and saved with them."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator


class LeviathanConfig(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  architecture: Literal["leviathan"] = Field(
    default="leviathan", description="The model to train, a key of mobydick.models.MODELS."
  )
  latent_size: PositiveInt
  gnn_msg_steps: PositiveInt | tuple[NonNegativeInt, ...] = Field(
    description="Message passing steps on the mesh; for a hierarchy, the steps along a V-cycle, on each mesh from the "
    "finest to the coarsest and back: [4, 8, 4] for two meshes, [2, 2, 8, 2, 2] for three.",
  )
  hidden_layers: NonNegativeInt
  per_variable_weights: dict[str, float] = Field(default_factory=dict)
  decoder: Literal["gnn", "interpolation"] = Field(
    default="gnn",
    description="How the grid takes the result of the mesh. gnn: a message passing step from the 3 vertices around each "
    "grid point, as in GraphCast. interpolation: the change of the mesh's latent state over its steps, interpolated with "
    "the barycentric weights of the graph store and added to the grid point's own latent state (a multigrid correction): "
    "no arrays over the edges, much less memory on fine grids.",
  )
  mesh2grid_edge_normalization_factor: Annotated[float, Field(gt=0)] | None = None
  level_weights_coord: str = Field(
    default="depth",
    description="Coordinate along the level dimension from which the loss weights of the levels are computed: linear "
    "in it, summing to 1 (e.g. depth, or level for the positions of the selected levels); or thickness, weights in "
    "proportion to the layer thickness (from the store's depth_bnds; level_weights_decreasing does not apply).",
  )
  level_weights_decreasing: bool = Field(
    default=True, description="Whether the level weights decrease as the coordinate grows (deeper levels weigh less)."
  )

  @model_validator(mode="after")
  def check_decoder(self) -> "LeviathanConfig":
    if self.decoder != "gnn" and self.mesh2grid_edge_normalization_factor is not None:
      raise ValueError("mesh2grid_edge_normalization_factor applies to the edges of the gnn decoder only")
    return self

  @property
  def cycle_steps(self) -> tuple[int, ...]:
    """The message passing steps along the V-cycle: 2 n - 1 numbers for n meshes."""
    return (self.gnn_msg_steps,) if isinstance(self.gnn_msg_steps, int) else self.gnn_msg_steps

  @model_validator(mode="after")
  def check_cycle(self) -> "LeviathanConfig":
    if len(self.cycle_steps) % 2 == 0 or not any(self.cycle_steps):
      raise ValueError(f"gnn_msg_steps must have 2 n - 1 numbers for n meshes, not all 0, not {self.gnn_msg_steps}")
    if len(self.cycle_steps) > 1 and self.decoder != "interpolation":
      raise ValueError('A hierarchy of meshes needs decoder = "interpolation"')
    return self
