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
"""The data: the standardized anomaly stores and their statistics, written once (`download`, `moby-dick
download`, `compute-mask`, `compute-climatology`, `standardize`, `compute-tendency-std`), and the training samples read from them (`source`, `stores`,
`pipeline` with Grain, `grain_runtime`, `windows`, `solar_radiation`); settings in `config`, commands in `commands`.

No model or training code: it may import `mobydick.config`, `mobydick.task`, `mobydick.geometry` and
`mobydick.xarray_utils`.
"""
