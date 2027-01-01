# Moby-Dick

[![codecov](https://codecov.io/gh/stefanocampanella/moby-dick/graph/badge.svg)](https://codecov.io/gh/stefanocampanella/moby-dick)

Moby-Dick is a code base for deep-learning models of the global ocean circulation. It learns the daily evolution of
the ocean from reanalysis data on unstructured triangular meshes that follow the coastlines. Its first model,
**Leviathan**, is a graph neural network derived from DeepMind's
[GraphCast](https://www.science.org/doi/10.1126/science.adi2336) and adapted from the atmosphere to the ocean: depth
levels instead of pressure levels, land masks, sea ice, and atmospheric and river forcings.

> [!NOTE]
> The project is in an early stage (alpha): models train and validate, but there are no released weights, evaluation
> tools or stable interfaces yet. `TODO.md` lists the open work.

## Data

Training uses ARCO-OCEAN version 2, daily data at 0.25° (also 0.5° and 1°) and 49 depth levels that combine the
GLORYS12 ocean reanalysis with ERA5 atmospheric fields:

| Group | Variables |
|---|---|
| Targets, also inputs | sea surface height `zos`; temperature `thetao`, salinity `so` and currents `uo`, `vo` at depth |
| Static inputs | bathymetry `deptho`; sea fraction of each cell `seafrac`; ERA5's geopotential `z` and land-sea mask `lsm` |
| Forcings, also inputs but for the solar radiation at the top | eight ERA5 atmospheric variables (wind, dew point and temperature at the surface, sea-level pressure, downward radiation, precipitation) and the top-of-atmosphere solar radiation |

Sea ice is in the dataset but not used.

ARCO-OCEAN, an Icechunk repository, is copied once into a local Zarr store (`moby-dick download`), and everything else is
computed from the copy: the mask of the grid, the climatology of each cell with its linear trend (`moby-dick
compute-climatology`), and the store training reads (`moby-dick make-training-store`). That store has anomalies from the
climatology and its trend, or raw fields, variable by variable, in their units. Precipitation becomes two features (wet day
or not, and the logarithm of the amount on wet days), and the top-of-atmosphere solar radiation is computed and added.
Training reads that store with [TensorStore](https://google.github.io/tensorstore/)
and [Grain](https://github.com/google/grain) workers.

## Models

Models live in subpackages of `mobydick` and share data loading, meshes, losses, normalization and the training loop.
A training config selects one with `[model] architecture` (`mobydick.models.MODELS`).

**Leviathan** (`mobydick.leviathan`) is an encoder–processor–decoder graph neural network:

- the **encoder** maps ocean grid points to the mesh vertices within a radius;
- the **processor** passes messages between mesh vertices for `gnn_msg_steps` steps;
- the **decoder** interpolates back to the ocean grid points from the vertices of their closest triangles.

The model reads these graphs from a graph store written with the mesh: the grid and its ocean mask, the mesh, and the
encoder, processor and decoder edges, so training and analysis run on the same graphs and build none of their own.

It reads the ocean and the atmosphere of today and their change since yesterday, and the change of the atmosphere to
tomorrow. It predicts one day ahead: the residual with respect to the input state, scaled by the standard deviation of the daily
changes at that level. The loss has a mask per variable and depth level, weighs each point by its sea area (cell
area × sea fraction) and levels by depth (or layer thickness), and leaves out land. Training and validation can roll
the one-step model out over several days, each from the prediction of the one before (no command for forecasts yet).

**Meshes** are generated from coastline shapefiles with seamsh and gmsh,
from the size fields of a TOML config (uniform, shore proximity, bathymetry). `configs/mesh` has uniform meshes from 25
to 200 km and hierarchies. The production model (`configs/training/production_run.toml`) runs on a hierarchy of a 20 km and an 80 km mesh, with
`[8, 8, 8]` message passing steps down and up (`docs/mesh-hierarchy.md`). An icosahedral multi-mesh as in GraphCast is available for comparison
(experimental).

**Training** is data parallel over GPUs and nodes (JAX `shard_map`), in bfloat16. It runs on any number of nodes, saves
Orbax checkpoints, validates on held-out years, logs to TensorBoard, and saves and exits cleanly when Slurm preempts the
job. Memory options (`[policy]`) trade compute for GPU memory: rematerialization, host offloading, a scanned processor
and chunked edge updates.

## Installation

The code runs in an Apptainer image built with Spack on the NVIDIA JAX container (`spack.yaml`,
`spack/templates/container/moby-dick.def`):

```bash
spack env create --dir spack-env spack.yaml
spack -e spack-env containerize > moby-dick.def
apptainer build moby-dick.sif moby-dick.def
```

Set `APPTAINERENV_PYTHONPATH` to the checkout's `src` directory to run the sources without rebuilding the image.

This training image holds no mesh generator. Meshes are made in the mesh image (`containers/mesh.def`: conda-forge's
GDAL and gmsh, `containers/mesh-environment.yml`, and moby-dick with the `mesh` extra):

```bash
apptainer build moby-dick-mesh.sif containers/mesh.def
```

Without containers, Python 3.12 and GDAL 3.13.1 are needed; then:

```bash
pip install -e . --group dev            # training and every command but make-ocean-mesh
pip install -e ".[mesh]" --group dev    # also make-ocean-mesh (gmsh and seamsh)
```

PyPI has no gmsh wheel for Linux on aarch64: there, install gmsh first (e.g. `python-gmsh` from conda-forge).

The distribution is called `moby-dick` and the import package `mobydick`. It is not on PyPI yet.

## Usage

Every step is a subcommand of `moby-dick`, configured by a TOML file in `configs/`:

| Command | What it does |
|---|---|
| `moby-dick download DATASET OUTPUT --config configs/data/dataset.toml` | copy the dataset, as published, into a local Zarr store (input: ARCO-OCEAN's Icechunk repository, local or on S3, at a branch, tag or snapshot) |
| `moby-dick compute-mask DATASET OUTPUT --config configs/data/mask.toml` | write the ocean mask of the grid, for the mesh commands, from the local copy |
| `moby-dick compute-climatology DATASET OUTPUT --config configs/data/climatology.toml` | fit a constant, a linear trend and annual harmonics at each cell of the local copy, and the statistics of precipitation |
| `moby-dick make-training-store DATASET CLIMATOLOGY OUTPUT --config configs/data/training_store.toml` | write the store training reads: anomalies, or raw fields with `--set 'anomalies=[]'` |
| `moby-dick compute-scales STORE OUTPUT` | the mean, standard deviation and daily change of the store per variable and level, by which training normalizes |
| `moby-dick make-ocean-mesh CONFIG OUTPUT.zarr [--msh FILE]` | generate an ocean mesh (`configs/mesh/`) and the model's graphs on the grid of the mask, a Zarr graph store |
| `moby-dick make-icosahedral-mesh CONFIG OUTPUT.zarr` | the same for the icosahedral multi-mesh (experimental) |
| `moby-dick make-ocean-mesh configs/mesh/hierarchy_20km_80km_coast_20km.toml OUTPUT.zarr` | a hierarchy of ocean meshes (`[[levels]]`) in one graph store, with the graphs between levels |
| `moby-dick graph-statistics CONFIG REGIONS [--json OUTPUT.json]` | statistics of the graphs of a graph store (`configs/analysis/`) |
| `moby-dick train CONFIG OUTPUT TRAIN_DIR [--continue]` | train a model (`configs/training/`) and save it to the directory `OUTPUT` |
| `moby-dick evaluate CONFIG MODEL OUTPUT` | the errors of a saved model and of persistence over the validation days, in the units of the fields, by day and level |

Paths of inputs in the TOML files (the training store, its scales, graph stores, the mask, the coastline, the bathymetry)
are relative to one data directory, `moby-dick --data-dir DIR COMMAND …` or the environment variable
`MOBYDICK_DATA_DIR` (default: the current directory), e.g. `geometry/hierarchy_20km_80km_coast_20km.zarr`; absolute paths and URLs are used
as they are. Paths given as arguments (settings files, outputs) are relative to the current directory.

A saved model is a Zarr directory, like the data and the graph stores: the parameters (group `params`, one array per
parameter of each Haiku module) and, as JSON attributes of the root group (`settings`), the settings of the model, the
task at the depth levels it was trained on, the scales of its normalization, its description and license
(`mobydick.training.saved_model.load_model`). Running it also needs its graph store.

Every command takes `--set KEY=VALUE` (repeatable), which overrides one setting of its TOML file, e.g.
`--set model.gnn_msg_steps=8`: an ablation needs no copy of the file.

Every command prints a banner to standard error first; set `MOBYDICK_NO_BANNER=1` to turn it off. The Grain loader
reads its settings from `MOBYDICK_GRAIN_*` environment variables (`mobydick.data.grain_runtime.GrainRuntimeConfig`).

## Running on a cluster

`scripts/train.sh` and `scripts/data.sh` run the commands in the image with the inherited environment, binding the
data under `/data` in the container (the data directory of the training configs); they work on any cluster. Cluster-specific settings live under `clusters/<name>/`.
`clusters/jupiter` has the environment, Slurm jobs, a mesh study and JUBE benchmarks for the JUPITER booster (GH200
GPUs, Jülich Supercomputing Centre):

```bash
sbatch --nodes=8 clusters/jupiter/slurm/train.slurm production_run model train_dir
```

`clusters/leonardo` has the environment and the Slurm jobs for the Leonardo booster (four 64 GB A100 per node, CINECA), set
up for the data at 1°: `build.slurm` builds the images on the serial partition, `data.slurm` runs the commands that
prepare the data there (the download) or on CPU nodes, `train.slurm` trains; each explains its use with `--help`.

```bash
sbatch clusters/leonardo/slurm/build.slurm moby-dick.sif moby-dick.def
sbatch --qos=boost_qos_dbg clusters/leonardo/slurm/train.slurm demo_5000 model train_dir --set training_steps=200
```

## Repository layout

| Path | Contents |
|---|---|
| `src/mobydick/` | the package, one subpackage per area (see "Code layout") |
| `configs/` | data, mesh and training settings |
| `scripts/` | portable launchers for Apptainer |
| `clusters/` | cluster-specific environments, jobs and benchmarks |
| `tests/` | pytest suite (synthetic data, CPU only) |
| `notebooks/` | notebooks on the meshes, the data and the choices behind the models, as jupytext files |
| `docs/` | logbook, findings on the data, slides of the ESiWACE3 hackathon on JUPITER |

## Code layout

| Package | Contents |
|---|---|
| `mobydick.cli` | the `moby-dick` command group; each command is imported only when it runs |
| `mobydick.config`, `mobydick.task` | reading TOML settings; the variables and levels of a task |
| `mobydick.geometry` | coordinate systems, barycentric coordinates, the grid and its mask |
| `mobydick.graphs` | meshes, the icosahedral multi-mesh, the graphs of a model and their graph stores |
| `mobydick.meshing` | ocean meshes with seamsh and gmsh (the `mesh` extra, GPL) |
| `mobydick.graph_statistics` | statistics of the graphs of a model |
| `mobydick.data` | the local copy of the dataset, the mask, the climatology, the training store, its scales and the training samples (Grain pipeline) |
| `mobydick.gnn` | typed graph networks (from GraphCast) |
| `mobydick.predictors` | predictor interface, losses, normalization, masks, autoregressive rollouts |
| `mobydick.leviathan`, `mobydick.models` | the Leviathan model; the registry of models |
| `mobydick.training` | the training loop, checkpoints, saved models, data parallelism |
| `mobydick.xarray_utils`, `mobydick.plotting` | xarray with JAX arrays; plots of fields and graphs |

Packages follow the same conventions: settings in `config.py` (pydantic models that reject unknown keys), click
commands in `commands.py` (they read the settings and call the package's functions), the rest named after what it does.
Lower layers do not import higher ones: the graphs and the meshes load no JAX, the data pipeline no model or training
code, and only `mobydick.meshing` imports gmsh and seamsh; `tests/test_dependencies.py` checks the rules.

## Development

```bash
apptainer run moby-dick.sif python -m pytest --cov     # tests, coverage of at least 80 %
apptainer exec moby-dick.sif pre-commit run --all-files # ruff, ShellCheck, REUSE, ty
```

The same checks run on GitHub Actions for every pull request, and the coverage report goes to
[Codecov](https://codecov.io/gh/stefanocampanella/moby-dick). See `CONTRIBUTING.md` for how to contribute.

## License and attribution

Moby-Dick is licensed under the Apache License, Version 2.0 (`LICENSE`); images are licensed under CC BY 4.0. It
started as a fork of [GraphCast](https://github.com/google-deepmind/graphcast) (Copyright 2023 DeepMind Technologies
Limited, Apache-2.0): files with code from GraphCast keep its copyright notice and are listed in `NOTICE`. The license
grants no rights to the names of DeepMind, Google or GraphCast, which are used here only to describe the origin of
the work. Licensing follows the [REUSE specification](https://reuse.software/spec-3.3/).

Data: the training data are ARCO-OCEAN v2, built from the Copernicus Marine Service's global ocean reanalysis
GLORYS12 (product GLOBAL_MULTIYEAR_PHY_001_030, https://doi.org/10.48670/moi-00021) and from the Copernicus Climate
Change Service's ERA5 reanalysis (Hersbach et al. 2020, https://doi.org/10.1002/qj.3803; data
https://doi.org/10.24381/cds.adbb2d47). Models trained on them, their predictions and derived data must credit
"E.U. Copernicus Marine Service Information" and "Contains modified Copernicus Climate Change Service information"
(the attribution terms of the two licences). The coastlines of the meshes are Natural Earth's (public domain).

Third-party software:
- **Mesh generation:** the optional `mesh` extra installs gmsh (GPL-2.0-or-later) and seamsh (GPL-3.0-or-later as
  of 0.6.0+fork). Only `moby-dick make-ocean-mesh` loads them (`mobydick.meshing`). The mesh image (`containers/mesh.def`) combines them
  with moby-dick and is distributed under GPL-3.0-or-later terms.
- **Training image:** it is built on NVIDIA's JAX container, under NVIDIA's own terms, and holds no GPL code. Its
  recipe (`spack.yaml`, `spack/templates/container/moby-dick.def`) is published, not the image: whoever builds it
  accepts NVIDIA's terms. Meshes and trained models are outputs, not covered by these licenses.

GraphCast is described in:

> Remi Lam et al., Learning skillful medium-range global weather forecasting, *Science* 382, 1416–1421 (2023),
> [doi:10.1126/science.adi2336](https://www.science.org/doi/10.1126/science.adi2336).
