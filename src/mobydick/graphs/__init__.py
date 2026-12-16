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
"""Meshes and the graphs of a model, built once and stored in graph files.

Mesh types and topology (`mesh`), the icosahedral multi-mesh (`icosahedral`), the encoder and decoder connectivity
(`connectivity`, `pruning`), the graphs of a model (`model_graphs`) and their NetCDF-4 graph files (`graph_file`); its
settings (`config`) and `moby-dick make-icosahedral-mesh` (`commands`). The ocean meshes are made by
`mobydick.meshing` (GPL extra), which writes its graph files with this package.

Numpy and scipy only: no JAX, no data pipeline, no gmsh or seamsh; it may import `mobydick.geometry`.
"""
