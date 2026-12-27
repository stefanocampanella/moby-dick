# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**Moby-Dick** (repository `moby-dick`): deep-learning models of the **global ocean circulation** (ARCO-OCEAN /
GLORYS data, depth levels instead of pressure levels). It started as a fork of DeepMind's GraphCast and was renamed on
8 Nov 2026 (legal reasons, Apache-2.0 §6, and divergence from upstream). Names: distribution and command `moby-dick`,
umbrella import package `mobydick` (shared code), one subpackage per model (first: `mobydick.leviathan`, class
`Leviathan`, Haiku module `leviathan`), environment variables `MOBYDICK_*` for all models (model-specific ones
`MOBYDICK_<MODEL>_*`), image `moby-dick.sif`. GraphCast stays named where the text describes the origin (headers,
NOTICE, comparisons with upstream); data paths and the checkout directory still say `graphcast`.
Leviathan runs on unstructured triangular ocean meshes (made with seamsh and gmsh, stored with the model's grid and
graphs in Zarr v3 graph stores since 17 Dec 2026, NetCDF-4 graph files from 14 Dec, UGRID mesh files from 27 Nov,
`.msh` before), not the icosahedral
multi-mesh. The main target system is JUPITER (JSC, GH200 GPUs, Slurm partition `booster`).
The README describes the project (rewritten on 8 Nov 2026); `TODO.md` lists open work.

## Environment and commands

Code runs inside an Apptainer image (`moby-dick.sif`, built from `spack/templates/container/moby-dick.def`:
NVIDIA JAX container `nvcr.io/nvidia/jax:26.09-py3` plus GDAL/PROJ from Spack). `clusters/jupiter/.env` sets
`APPTAINERENV_PYTHONPATH` to `src/`, so source edits take effect without rebuilding the image. Python is 3.12.

- CLI (`src/mobydick/cli/__init__.py`, click, every command imported only when it runs; every command first prints the
  banner `src/mobydick/cli/assets/banner.txt` to
  stderr, on rank 0 only, `MOBYDICK_NO_BANNER=1` to silence it; `python -m mobydick` works too; paths of inputs in the
  settings files are relative to the data directory, `moby-dick --data-dir DIR` or `MOBYDICK_DATA_DIR`, default the
  current directory, unless absolute (since 16 Dec 2026; before, absolute container paths `/data/...`), and the
  shipped configs name them `geometry/…`, `dataset`, `scales`, `mask`, `bathymetry/…`):
  `moby-dick train CONFIG.toml OUTPUT TRAIN_CKPT`,
  `moby-dick make-ocean-mesh CONFIG.toml OUTPUT.zarr [--msh FILE]` (mesh from `configs/mesh/*.toml`, written with the
  grid of the training mask and the model's graphs as a graph store, see "Graph stores" below; `--msh` also writes the
  mesh alone in gmsh's format, for viewing; run it in the mesh image (`containers/mesh.def`; the training image has
  no gmsh since 27 Nov 2026) with the data directory holding `geometry/ne_10m_coastline` and `mask`, e.g.
  `apptainer exec --bind data/geometry:/data/geometry --bind MASK:/data/mask moby-dick-mesh.sif moby-dick --data-dir
  /data make-ocean-mesh configs/mesh/uniform_120km.toml data/geometry/uniform_120km.zarr`; the `bathymetry_*` and
  `lambrechts` configs also need `bathymetry` in it; the coastline coarsening is the minimum of
  `[[coarsen_boundaries.fields]]`, like the mesh size of `[[fields]]`; there is no `--data-path` since 12 Nov 2026;
  `combine-meshes` and `compute-grid-basis` were removed on 14 Dec 2026: hierarchies come from one config, the decoder
  weights are in the graph store),
  `moby-dick make-icosahedral-mesh CONFIG.toml OUTPUT.zarr` (experimental: the icosahedral multi-mesh on the WGS84
  ellipsoid, for comparison with the ocean meshes; settings `splits`, `description`, `license` and `[graph]` in
  `configs/mesh/icosahedral_*.toml`, `IcosahedralMeshConfig`; `graph.path` of a training config can point to the
  output; `icosahedral_6.toml`, GraphCast's 6 refinements, gives 40,962 vertices, 327,660 directed edges, finest
  edges 110–132 km, 11.6 MB as `.msh`). Its graph store holds the finest triangles, the edges of all levels as the
  processor's edges, and GraphCast's mesh size (longest finest edge) at every node. Trained on 8
  Nov 2026 against the ocean meshes (see "Icosahedral multi-mesh vs ocean mesh" below), from
  `data/geometry/icosahedral_6.msh` (to be regenerated as `.zarr`).
- Graph statistics: `moby-dick graph-statistics CONFIG.toml REGIONS.toml [--json OUTPUT.json]` (package
  `mobydick.graph_statistics`: `config`, `graphs`, `structure`, `geometry`, `squashed`, `quantities`, `compute`,
  `report`, `commands`;
  `configs/analysis/graph_statistics.toml`, the production model: `graph`, the model's graph store (`geometry/uniform_50km.zarr`
  in the data directory, as in the training configs), and
  `message_passing_steps`, one per mesh, finest first; until 13 Nov 2026 the mask and meshes were CLI arguments, until
  14 Dec 2026 settings, with the encoder radius): the graphs of a model read from its graph store, the graphs it trains
  on: encoders grid → mesh 0
  and mesh i−1 → mesh i, processors, decoders mesh i → mesh i−1 and mesh 0 → grid (mesh-to-mesh graphs follow the
  grid's rules until hierarchical models define theirs). Every graph: nodes, edges, geodesic edge lengths; encoders:
  degrees; processors: degrees, density, one-way edges, connected components and isolated nodes (scipy `csgraph`),
  and in the largest component the diameter (2-sweep lower bound) and shortest path lengths in hops from
  `num_sources` sampled nodes (0 = exact; breadth-first searches in chunks of 64 sources), and triangle quality (area,
  `gamma` = 2 × inradius / circumradius as in gmsh and seamsh's tests, angles, edge ratio, inverted faces), with the
  shares of faces beyond thresholds (gamma < 0.5 and < 0.8, smallest angle < 15° and < 30°, largest > 90°), where the
  faces with gamma < 0.8 are (touching the boundary, one row in, deeper), pass/fail against `[quality_targets]`
  (agreed 12 Nov 2026 for 25–400 km: worst gamma ≥ 0.4, under 1 % of faces below 0.8, smallest angle ≥ 15°; the
  degree-6 target was dropped as too strict), and a warning in the log for each component of at most
  `small_component_max_faces` faces (an enclosed sea meshed as one triangle);
  coverage of each pair of levels; the squashed grid-to-grid graph (`[squashed]`; i → j when the input at i reaches
  the output at j through encoders, steps and decoders; a hierarchy is a V-cycle, as the planned hierarchical
  processor: steps on each mesh on the way down, then each decoder ORs the coarser result into the finer mesh's state
  of the way down, the U-Net skip connection): out-degrees (domain of influence, forward) and in-degrees (receptive
  field, backward with the transposed operations in reverse order) from `num_sources` sampled grid nodes, by
  propagating boolean indicator blocks through the boolean sparse matrices (scipy's boolean products are OR of ANDs;
  each step is x ← x OR P x, so L steps give (I + P)^L = I + P + … + P^L, the nodes within at most L hops; the
  adjacency I + D (I + P)^L E is never formed), and the horizon, the geodesic length of its edges (at most
  `max_targets` per sampled node, weighted by out-degree), with mean distances per sender and per receiver; basin
  connectivity (`[[basin_connections]]` of the settings, basin and nearby ocean by name, nodes in both counting for
  the basin; the regions are in REGIONS.toml, `configs/analysis/ocean_regions.toml`, `RegionsConfig`: `[[regions]]`
  with a name and a list of polygons of (longitude, latitude) vertices each, longitudes in [-180, 360] so that a region
  may cross the antimeridian, CC BY-NC-SA 4.0 as partly based on IHO data; the command checks that every connection
  names regions of it): exact shares of each region's nodes whose input reaches the other, from one column per region
  marking all its nodes, and the fewest steps on every mesh linking them, by bisection up to `max_steps_to_connect`.
  Prints rich tables to stdout; with `--json` (optional since 15 Dec 2026) it also writes the same values, each with a
  description, to a JSON file (with the settings).
  Simplified on 15 Dec 2026: networkx (and the `graph-gpu` extra with nx-cugraph) removed from the project; dropped
  the distances in km along the mesh, the geodesic distances and the detour, the path metrics of components other
  than the largest, aspect ratio and volume-length, the histograms, the per-degree node counts, the decoder's
  3-edges check, duplicate edges, the timings in the log, and 19 of the 30 basin connections (with their regions).
  The 50/120/300 km hierarchy × [16, 16, 16] takes 31 s on the laptop (56 s before), 1.4 GB, a 44 KB JSON (160 KB).
  - **Path metrics scale with the mesh** (11 Nov 2026, all uniform meshes, 32 sources): the mean shortest path is
    L = 0.517 · N^0.504 hops (N nodes, within 2.3 % on every mesh), i.e. L × median edge length ≈ 11,400–11,900 km at
    every resolution (13 Nov 2026: that is the length of the paths along the mesh, 11,230–12,000 km, not the
    distance between the points: the mean geodesic distance between two ocean nodes is 9,880–10,030 km on every
    uniform mesh, πR/2 = 10,008 km as on a whole sphere; mean detour 1.14–1.22, median 1.06–1.09, from the zig-zag
    along edges and paths around continents; distances in km and the detour are no longer computed since 15 Dec 2026); diameter ≥ 1.37 · N^0.49 (233 hops at 120 km, 515 at 50 km, 1,034 at 25 km). Average
    betweenness is exactly (L − 1)/(N − 2) and closeness ≈ 1/L (checked with exact networkx values on small
    meshes), so both scale as N^−0.5 and were dropped. The icosahedral M6 multi-mesh: L = 7.8, diameter ≥ 14.
  - **Horizon of the squashed graph** (13 Nov 2026, job 2881277, `docs/jupiter-hackathon/results/graph_horizon-2026-11-13`):
    on uniform meshes the mean horizon is 0.60–0.67 × steps × median edge, the largest 1.13–1.51 ×; 50 km × 16: a
    grid point reaches 5,863 others on average (0.85 % of the ocean), mean 495 km, at most 907 km; 120 km × 8: 8,637,
    623 km; icosahedral M6 × 16: every grid point (78 % with 8 steps, mean 8,770 km); 50 km + 120 km × 16 (V-cycle):
    5.9 %, 1,604 km. Uniform meshes × 16 from 200 to 50 km lose horizon (1,837 → 495 km) and gain 14 % in validation
    loss: resolution, not reach, limits the skill today, except for `zos`.
  - **Basin connectivity** (13 Nov 2026, job 2883258, same report): the Black Sea is cut off from the Aegean in every
    uniform-mesh model: 28–30 steps link them on every mesh from 200 to 25 km (the 3 km elements of the refined
    straits and Marmara set the hops, not the base size); icosahedral M6 1 step, 50 km + 120 km hierarchy 14–15 on each of its two meshes (28–30 in all). The
    Sea of Azov is linked to the Black Sea directly (0–1). Distance-limited: Hudson Bay–Labrador Sea 6 / 21 / 41 steps
    and Baltic–North Sea 2 / 9 / 18 at 200 / 50 / 25 km (at 50 km × 16 Hudson Bay is cut off, 0.1 % of the Baltic
    reaches the North Sea); the Mediterranean, Red Sea, Persian Gulf and Gulf of California connect within 0–6 steps.
    30 connections since 13 Nov 2026 (job 2884014): 22 added for the Sea of Marmara, Seto Inland Sea, Lake Maracaibo,
    Sea of Japan, Baffin Bay, White Sea, Gulf of Corinth, the Indonesian throughflow seas, Gulf of Boothia, Foxe Basin
    and the Sulu and Bohol Seas, one per opening, polygons from the IHO Sea Areas v3 of Marine Regions (CC BY-NC-SA 4.0: in their own file, grown
    0.3°, neighbours removed, simplified) or drawn after the documented straits; maps in
    https://claude.ai/artifact/CTpqbrKCmtQkMzpuiKjgnq. Lake Maracaibo (2 grid points) and the Gulf of Corinth (8) are
    outside the mesh domain (no encoder edges, decoded from the neighbouring gulf); Gulf of Boothia–Foxe Basin needs
    62 steps at 50 km (Fury and Hecla Strait closed, path round Baffin Island); Indonesian seas–Pacific 12, Baffin
    Bay–Labrador Sea 20; most other new pairs meet at wide openings (0 steps). Since 15 Dec 2026, 11 connections
    remain: Mediterranean, Black Sea–Aegean, Red Sea, Persian Gulf, Baltic, Hudson Bay–Labrador Sea, Baffin
    Bay–Labrador Sea, Indonesian seas–Pacific, Gulf of Boothia–Baffin Bay and –Foxe Basin, Foxe Basin–Hudson Strait
    (dropped: those outside the mesh domain, those meeting at wide openings in 0–1 steps on every mesh, and the
    Marmara and Azov pairs, which Black Sea–Aegean covers).
- Training run on JUPITER: `sbatch [--account=… --nodes=N] clusters/jupiter/slurm/train.slurm [--env-file F]
  [--config-dir D] [--tb-dir D] CONFIG_NAME OUTPUT_NAME TRAIN_CKPT_NAME`. It sources `clusters/jupiter/.env`
  (data paths, Grain and zarr settings) and calls `scripts/train.sh`, which binds DATASET (the training
  store), SCALES (SquashFS or directories) and `GEOMETRY_DIR` under `/data` in the container (no MASK since
  14 Dec 2026: the mask is in the graph store; `.env` keeps MASK for the mesh commands). Since 17 Dec 2026 `.env` and JUBE's
  `training.xml` point at the ARCO-OCEAN v2 stores in `$FSCRATCH/graphcast/data/ocean_v2/` (`anomalies.zarr`, `mask`,
  `scales` since 23 Dec 2026), which are still to be written with the shipped configs; the v1 stores stay
  in `anomalies/` until the v2 baselines exist.
  Use `--reservation=develbooster` for short tests on up to 4 nodes (its nodes jpbo-101-[01-08] are in maintenance
  until 29 Nov 2026, `maint_row_6.1`: until then use the normal queue). To test the code of a worktree, use an env file
  with `APPTAINERENV_PYTHONPATH` set to the worktree's `src` (the shared `.env` points at the main checkout) and
  submit from the worktree.
- Data preparation: `bash clusters/jupiter/slurm/data.slurm COMMAND ARGUMENTS...` on a login node (S3), or the same with
  `sbatch` on a booster node (no internet: local inputs only); it sources `clusters/jupiter/.env` and runs
  `scripts/data.sh`, which runs `moby-dick COMMAND` in the image (since 23 Dec 2026; before, `download.slurm` and
  `download.sh` with `--mask` and `--tendency-std`). `download DATASET OUTPUT --config configs/data/dataset.toml
  [--dataset-ref REF]` (the local copy), `compute-mask DATASET OUTPUT --config configs/data/mask.toml` (from the copy),
  `compute-climatology DATASET OUTPUT --config configs/data/climatology.toml`, `make-training-store DATASET CLIMATOLOGY
  OUTPUT --config configs/data/training_store.toml`, `compute-scales STORE OUTPUT`. See "Local copy of the
  dataset", "Climatology", "Training store" and "Normalization".
- `--set KEY=VALUE` (every command, `train.sh` too; since 23 Dec 2026) overrides a setting of the TOML file: a dotted key and
  a TOML value (text that is none is taken as a string), validated with the rest (`mobydick.config.apply_overrides`).
  The stores of `download` keep the final settings in their attribute `settings`.
- Mesh study: `clusters/jupiter/slurm/mesh_study.sh [--account A] STUDY SEEDS MESH:MSG_STEPS[:EDGE_CHUNK_SIZE[:HH:MM:SS]]
  ...` (demo_5000 on 8 nodes per case and seed, validation loss on held-out windows; jobs use the checkout's `src`;
  MESH is a uniform mesh's size, `GEOMETRY_DIR/uniform_MESH.zarr`, or another graph store's name, `GEOMETRY_DIR/MESH.zarr`).
- Benchmarks: JUBE in `clusters/jupiter/benchmarks/jube` (`uv sync`, then
  `uv run jube run training.xml --tag <sweep> [modifiers]`; add `dryrun` to check without submitting).
  Everything runs at all 50 levels (`production_run.toml`, coarse mesh × 8 steps unless a tag says otherwise); cases
  are `format:workers:threads:io_threads:nodes:cpus` (baseline `zarr_v2:4:2:16:1:72`), sweeps `loader` (6 layouts × 0x4 to 8x2), `io_threads`, `cpus`, `scaling`, `memfit`; jobs
  use the `src` of the checkout JUBE runs from. `run_final.sh` (loader, io_threads, cpus, scaling, `long`) /
  `run_memfit.sh` submit the standard experiments; `summarize.py RESULTS_DIR` writes the CSVs. Earlier results
  (10 levels, previous dataloader) are not comparable. Results of 29 Oct 2026 (`results/2026-10-29-alllevels`,
  `results/2026-10-29-memfit-alllevels`; REPORT.md and CSVs copied to `docs/jupiter-hackathon/results/
  {benchmark,memfit}-2026-10-29`, shareable report https://claude.ai/artifact/QaPPanmobJWisuDa8MN8ZR):
  - loader (coarse × 8, 1 node): all six layouts and 0x4 to 4x2 run at 0.48–0.55 s per step (compute 0.43–0.49 s, data
    0.013–0.05 s; the old dataloader took 2.4 s at 50 levels with 2x2); SquashFS 3–8 % slower; 8x2 filled the node's
    858 GB and hung at step 4 (12/12 jobs). Node memory peaks: 0 workers 580–630 GB, 1: 605–680, 2: 700–750, 4:
    840–857 GB; a sample is ~5.7 GB, the training processes ~580 GB per node. Threads only (0x4) waits least for data but
    computes 3–5 % slower.
  - io_threads 8/16/32: no difference; 8 CPUs per task instead of 72: 24 % slower; 1/2/4 nodes: 0.515/0.502/0.506 s per
    step (linear scaling); step 0 ends 83–105 s after launch.
  - memfit (50 levels, 9 targets): the defaults fit up to 50 km × 16 (1.29 s per step, 74 GiB) and 40 km × 8 (1.08 s);
    offloading (0 workers) adds 40 km × 14 (1.99 s); edge chunks add 35 km × 12 (2.87 s); 30 km and the fine mesh fit
    with none. Same limits as on 25 Oct. 40,000 steps take 5.6 h (coarse × 8) to 14.3 h (50 km × 16).
  The README there documents tags and findings; reports live in `results/<date>-<name>/REPORT.md` (gitignored)
  and are copied to `docs/jupiter-hackathon/results/` for the reveal.js presentation (`docs/jupiter-hackathon/index.html`).
- Tests: new code is tested with **pytest** in `tests/` (`test_<package>_<module>.py`, flat, e.g. `test_graphs_mesh.py`;
  shared fixtures in `tests/conftest.py`;
  pytest is in the `dev` dependency group, and `[tool.pytest.ini_options]` collects `tests/` and imports `src/`, not
  the package copy installed in the image). The image installs the `dev` group (since 27 Oct 2026; the recipe
  upgrades pip, as the base image's pip 24 cannot install dependency groups): run
  `apptainer run moby-dick.sif python -m pytest` from the repository root (798 tests on 17 Dec 2026, ~4 min on a login node when it is not busy, ~3 min on a booster node with `sbatch` (a 30-minute 1-node job runs `apptainer run moby-dick.sif python -m pytest` from the checkout), CPU
  only, also on compute nodes; `run`, like training, goes through NVIDIA's entrypoint, see "CUDA forward
  compatibility on JUPITER"). Add `--cov` for coverage (93 % on 7 Nov 2026, ~4.7 min; `fail_under = 80`). The tests set
  `JAX_PLATFORMS=cpu` and 4 host devices (`tests/conftest.py`). Tests use synthetic data (small Zarr stores in
  `tmp_path`) or, if needed, public ARCO-OCEAN data read anonymously: no AWS profile, credentials or network may be
  assumed. Every test has a docstring saying what it checks and why (the behaviour or the bug it guards against), not
  just restating its name. The `absltest` modules inherited from GraphCast were ported to pytest in Nov 2026.
- Lint, format, types and licensing are pre-commit hooks (`.pre-commit-config.yaml`): `ruff check --fix` and `ruff
  format` (**2-space indentation**, 120-column lines; the whole codebase was formatted in b210470, listed in
  `.git-blame-ignore-revs`: `git config blame.ignoreRevsFile .git-blame-ignore-revs`), ShellCheck, `reuse lint` and
  ty, plus gitleaks (staged changes only, `--staged`; settings and the allowlisted upstream false positives in
  `.gitleaks.toml`) and the bats tests. Run them in the image: `apptainer exec moby-dick.sif pre-commit run --all-files` (the first run downloads the
  hook environments: login nodes only), or `pre-commit install` to run them on each commit. The ty hook uses the
  environment's Python and adds the image's editable jax, jaxlib and flax (`/opt/jax`, `/opt/jaxlibs/jaxlib`,
  `/opt/flax`) as extra search paths; by hand: `apptainer exec moby-dick.sif ty check --python /opt/software/venv
  --extra-search-path /opt/jax --extra-search-path /opt/jaxlibs/jaxlib --extra-search-path /opt/flax src tests`.
  `src` and `tests` pass; where ty or the stubs cannot follow the code, use a targeted `# ty: ignore[rule]` with a
  reason. Notebooks are excluded from ruff.
- Shell scripts: **bats-core** tests in `tests/bats` (since 27 Nov 2026; layout as in arco-ocean): bats-core v1.14.0,
  bats-support v0.3.0, bats-assert v2.2.4 and bats-file v0.4.0 are git submodules in `tests/bats/helpers` (`git
  submodule update --init`); `common.bash` gives each test its own project directory and stand-ins (`stub`) for
  `apptainer`, `srun`, `sbatch` and `module`, which record their calls. They cover `scripts/data.sh`,
  `scripts/train.sh` (skipped without GNU getopt, e.g. on macOS) and the JUPITER launchers (`train.slurm`,
  `data.slurm`, `mesh_study.sh` with the real `demo_5000.toml`). Run `tests/bats/helpers/bats-core/bin/bats
  tests/bats` (a few seconds). ShellCheck checks them too (settings in `tests/bats/.shellcheckrc`).
- CI (`.github/workflows/ci.yml`, GitHub Actions, pushes to `develop`/`main` and pull requests), five independent
  jobs: `lint` (ruff and ShellCheck hooks, `setup-python` and pre-commit only), `reuse` (the REUSE hook), `secrets`
  (gitleaks v8.30.1, checksummed release binary, over the whole history of every fetched branch: `fetch-depth: 0`),
  `bats` (the shell tests, with the submodules) and `tests`:
  Python 3.12 with GDAL 3.13.1 from conda-forge (micromamba; keep in sync with `spack.yaml`), the package and dev group
  from PyPI, the ty hook, and `pytest --cov` with the 80 % gate (run even if ty fails); `coverage.xml` is an artifact and is uploaded to Codecov
  (`codecov/codecov-action`, secret `CODECOV_TOKEN`; upload errors do not fail the run; badge in the README). PROJ is
  not pinned: conda-forge's GDAL 3.13.1 builds need PROJ >= 9.8.1, while the image has GDAL 3.13.1 with PROJ 9.7.0
  (and pyproj 3.8.0 with its own PROJ 9.8.1, from the wheel); the CI log prints the same four versions. Pushing
  workflow files needs a GitHub token with the Workflows permission (fine-grained) or `workflow` scope.
- Image rebuild (needed after dependency changes; `src/` comes from `APPTAINERENV_PYTHONPATH`; and once after the
  subpackages PR of 16 Dec 2026, whose console script is `mobydick.cli:cli`: the `moby-dick` command of an image built before runs
  `from mobydick import cli` on the current sources, gets the `mobydick.cli` package and fails with `TypeError:
  'module' object is not callable`. `scripts/train.sh` and `scripts/data.sh` run `python -m mobydick`, which
  works with any image; run the other commands the same way in old images, e.g. `apptainer exec moby-dick.sif python
  -m mobydick make-icosahedral-mesh ...`):
  `spack env create --dir spack-env spack.yaml`, `spack -e spack-env containerize > moby-dick.def`, then
  `env APPTAINER_CACHEDIR=$FSCRATCH/.apptainer apptainer build moby-dick.sif moby-dick.def`. Build to a separate file
  first and ask before replacing the shared `moby-dick.sif`: running jobs use it. Run `containerize` from the checkout
  whose `pyproject.toml` and `src/` the image should contain (a worktree works with
  `spack -e /e/project1/e-dev-2026d09-119/graphcast/spack-env`, as long as that environment was created from the
  current `spack.yaml`: it keeps a copy, and the template is `container/moby-dick.def` since the rename); the build
  takes ~6 min on a login node (40 min when the login node is busy, as on 12 Nov 2026: the current image, with
  seamsh v0.6.0+fork, was built then; the previous one is `moby-dick-2026-11-08.sif`). Previous images are kept as `moby-dick-YYYY-MM-DD.sif` (before the rename
  `graphcast-YYYY-MM-DD.sif`, which install the package as `graphcast`: with sources from `PYTHONPATH` they need
  `python -m mobydick`, and their `graphcast` command runs the old installed code). Past commands are in
  `~/.bash_eternal_history`.

### CUDA forward compatibility on JUPITER

These findings hold for JUPITER's booster nodes and the current image; on other clusters (other kernel drivers, GPUs
or container runtimes) the outcome differs and has to be checked again. The image's CUDA 13.4 user-mode driver
(`libcuda.so.615.71.09`, in `/usr/local/cuda/compat/lib.real`) is newer than the GH200 nodes' kernel driver
(610.57.04, CUDA 13.3), checked on 5 Nov 2026 (job 2698725, claude-work
`875379cd-19a4-4f43-a956-bd19e2b1b6a6/compat`):
- `apptainer run --nv` (training, `scripts/train.sh`) runs NVIDIA's entrypoint. Its bash sources `/etc/shinit_v2`
  (through `BASH_ENV`), which checks the compat library with `cudaCheck` and puts `lib.real` first in
  `LD_LIBRARY_PATH`: JAX loads the 615 library (`cuDriverGetVersion` 13040, "CUDA Forward Compatibility mode
  ENABLED" in the job output).
- `apptainer exec --nv … python` starts no shell: JAX loads the host's `libcuda` from `/.singularity.d/libs`
  (13030, minor version compatibility). Both work. The spack part of the image sets
  `LD_LIBRARY_PATH=/opt/views/view/lib:.:/.singularity.d/libs`, replacing NVIDIA's default (which listed
  `/usr/local/cuda/compat/lib`); the `.` comes from the generated recipe.
- `rm: cannot remove '/usr/local/cuda/compat/lib': Read-only file system` (once or twice per task, from every bash
  that sources `shinit_v2`, also bash children of Python) is harmless: the script removes and recreates the link to
  `lib.real` and touches a per-host marker so that the check runs once, which a read-only image cannot persist, so
  the check (about 1 s) repeats in each container. The link itself was made when the image was built.
- After a kernel driver upgrade to 615 or later, `cudaCheck` decides whether `lib.real` is used, and `exec` uses the
  host driver anyway: no rebuild needed for that.

## Local copy of the dataset

Since 23 Dec 2026 (plan: the normalization redesign; logbook) moby-dick copies ARCO-OCEAN once into a local Zarr v3 store
and computes everything else from it. `moby-dick download` (`data/download.py`): the variables, coordinates and
attributes as published, NaN on land included, one chunk per day and level, shards of 8 days × all levels (256 days for
2D fields), Blosc lz4; read with zarr-python and Icechunk (`data/icechunk_store.py`), written with TensorStore
(`data/zarr_store.py`), read by the other commands with TensorStore (`data.source.open_store`, which drops the `_FillValue`
attribute xarray adds). Its attributes hold the snapshot (`input_dataset`, `input_dataset_snapshot`) and the settings.
`moby-dick compute-mask` (`data/mask.py`) writes the mask from the copy, in Zarr v3. The size at 0.25° is about 10 TB
uncompressed, at 1° 650 GB.

## Climatology

`moby-dick compute-climatology DATASET OUTPUT --config configs/data/climatology.toml` (`data/climatology.py`, since 23 Dec
2026; before, arco-make computed 365-day means published in ARCO-OCEAN's `statistics` repositories).

- **Fit:** per cell and level, least squares of a constant, a linear trend (`trend` lists the variables) and K annual
  harmonics (`harmonics`), all together, over `period` (the training years). In terms of tau, the years of 365.2425 days
  from the middle of the period (attribute `epoch`). The store has the coefficients (`mean`, `trend` per year, `cos1`,
  `sin1`, …, float32); `climatology.evaluate(climatology, name, time)` gives the normal of any date. One pass, one level per
  thread, 256 days at a time: every cell has values on all days or none (an error otherwise), so all share one matrix.
- **Choices, measured at 1° (logbook, 20–23 Dec 2026):** K = 4 (2 to 6 within 1 % in cross-validation by years; the
  forcings need 4 near the poles); no trend for `uo` and `vo` (not significant: extrapolated, it makes 2019–2023 worse, mean
  |bias| 0.61–0.65 interannual std against 0.52–0.59); from 1993 rather than 2005 (better above 2,000 m, worse below, where
  GLORYS12's assimilation changed in 2004–2006). The anomalies average to 0 at every cell over the period.
- **Precipitation** (`[precipitation]`): the probability of a wet day (`tp_wet_probability`, at least 1 mm) and the mean of
  ln(tp / 1 mm) on wet days (`tp_log_mean`), per day of a 365-day year, over a Gaussian window (29 days, scale 7). The
  mean of a day is shrunk to the cell's yearly mean, and this to the global one, by `prior_days` = 2 wet days: finite in
  cells wet once or never (27 cells at 1° over the training years). On the wet days after the period, in windows with 1 to
  5 wet days, the rms error is 0.68 against 0.77 with a threshold of 5 days and the yearly mean below it.

## Training store

`moby-dick make-training-store DATASET CLIMATOLOGY OUTPUT --config configs/data/training_store.toml`
(`data/training_store.py`, since 23 Dec 2026): the store training reads (`data.source.TrainingStoreSource`), from the local
copy and its climatology, which must be of the same snapshot.

- **Anomalies or raw fields, by variable:** those in `anomalies` (all that vary in time, in the shipped config) are
  x − normal(t), the others x, both in their units, float32; `--set 'anomalies=[]'` gives a store of raw fields with the
  same variables and layout, for comparing the two. The normalization is done in training.
- **Precipitation:** `tp_wet`, the wet-day indicator (at least 1 mm), minus its probability as an anomaly; `tp`, ln(tp / 1 mm)
  on wet days, minus its climatology as an anomaly, and 0 on dry days in both cases. The threshold is the climatology's.
- **The rest:** values outside the sea are 0 (`masks`: `seafrac > 0`), and missing values elsewhere an error; static fields
  min-max normalized but those in `unnormalized`; the TOA radiation added (`[toa]`); no night rule for `ssrd`.
- **Provenance:** the attributes hold the snapshot, the settings of the store and of the climatology, its epoch and period.
- The normals are computed block by block from the coefficients, which are held once in memory (8.5 GB at 0.25°).

## Normalization

`moby-dick compute-scales STORE OUTPUT` (`data/scales.py`, since 23 Dec 2026, instead of `compute-tendency-std`): for every
variable of the training store that varies in time, per level as in GraphCast, `mean`, `std` and `diff_std` (root mean
square daily change), over the sea (where the grid nodes are), weighted by sea area, over the climatology's period (from the
store's attributes, so the two cannot differ). Training (`[normalization] scales`) gives the model (x − mean) / std and
predicts the daily change / diff_std.

- **The mean** is 0 for anomalies (at most 4e-6 std at 1°); raw fields need it (`so`: 34.7 psu, std 0.07–2).
- **Land:** the store has 0 there, which would become −mean / std (raw `so`: −17 at the surface, −522 at the deepest level):
  `InputNormalization` sets normalized values to 0 outside the sea at each level.
- **Cells do not matter one by one:** no floor, no rule for near-constant cells. The loss mask is the sea at each level
  (`seafrac > 0`) and decoded from the mesh (before, `tendency_std > 0` of the cell). At 1° the largest |value| of `so`
  goes from 2e11 (z-scores) to 228.
- **`asinh`** (none by default) lists inputs and forcings compressed by asinh after the normalization, for ablations: at 1°
  the kurtosis of the levels of `so` goes from 22 (median) to 4 and the largest value from 228 to 6. The targets, the
  residuals and the loss stay linear, so losses with and without it can be compared.
- **`skip_names`** lists the variables passed as they are (static fields, year progress); any other without scales is an error.
- **`residual_scales`** takes the daily changes from other scales: a model of raw fields with those of the anomalies has the
  same loss as a model of anomalies (an error of the anomaly is the same error of the field).
- **Resolution:** at 0.25° deep `so` changes in steps of 1.7e-4 psu (GLORYS12's packing), so 60 % of its daily changes are 0
  at 2,900 m and 74 % at 4,400 m; a scale per cell would amplify that rounding. bfloat16 resolves the anomalies, but not
  the daily changes of raw fields, below 2^-7 of the std on 17 of 49 levels of `so` and 11 of `thetao`: train on raw
  fields with `[policy] bfloat16 = false` to tell the effect of the precision from that of the representation.

## Standardized anomaly stores (until 23 Dec 2026)

The stores before then were z-scores with the climatology and standard deviation of each cell, written by `moby-dick
download` (then `standardize`, removed). What follows describes them and the measurements made with them.


`moby-dick standardize` (`data/standardize.py`, `moby-dick download` until 23 Dec 2026, settings in `data/config.py`) standardizes the raw
dataset once
(climatology alignment, filling, clipping, z-scores, min-max static fields, float32) and writes one local store;
training reads it with `data.source.StandardizedAnomalySource`, which adds the batch dimension, the `datetime`
coordinate and relative time (the previous `ARCOTimeseriesSource` did all of this per sample from the raw dataset,
climatology and anomaly_std; it was removed on 28 Oct 2026). `moby-dick compute-mask` (`download-mask` until 23 Dec 2026) writes the training mask: the
mask variable where positive (`name`, default `seafrac`, the sea fraction of ARCO-OCEAN v2; `glorys_mask` of v1
until 17 Dec 2026) at one depth position (`level`), as a single boolean `(lat, lon)`
DataArray (`configs/data/mask.toml`); the mesh commands read it (`geometry.grid.get_grid`: lat, lon, mask) and
store it in the graph store, from which training takes the grid (since 14 Dec 2026; before, from `[mask] path`).

- `tendency_std` (residual normalization in training) is the zero-mean standard deviation of the one-step differences
  of the standardized anomalies over the whole series, per variable and point (no time dimension). The copy in use,
  `/e/scratch/training2647/graphcast_data/zarr_v2/tendency_std` (also `s3://ogs-arco-ocean/tendency_std/res=0p25`,
  to be deleted there), was computed with arco-make's `diff_std` step, which is expensive: keep it. `moby-dick
  compute-tendency-std STANDARDIZED OUTPUT --config configs/data/tendency_std.toml` (`data.standardize.tendency_std`,
  `TendencyStdConfig`; `data.sh`/`data.slurm compute-tendency-std`) recomputes it from a standardized store,
  in float64, with Dask chunks of 256 days of one depth level. A std of 0 stays 0 (constant series, out of the loss:
  convention 6); training rejects missing or negative values (`stores.get_tendency_std`). Since 17 Dec 2026
  `TendencyStdConfig.period` (inclusive dates, in the output's `period` attribute) limits the differences to some
  days: the shipped config takes the training years (1993-01-01 to 2019-06-30) and the five targets. Full recomputation (28 Oct 2026, booster node, 32 threads): 34.6 min,
  `$FSCRATCH/graphcast/data/anomalies/tendency_std_recomputed`. Comparison with the copy, all 27 variables and levels
  (scripts and CSV in `$PROJECT/claude-work/5ec59923-bcb3-483e-a402-cd793d0e8df5/tendency_report*`); every difference
  has one of four causes:
  1. Feb 29: arco-make converted to a 365-day calendar, dropping it; the store keeps it. Median relative difference
     3–6e-4 everywhere; without Feb 29 the recomputation matches the copy within 1e-7 (float32), including the few
     points of clean series more than 5% apart (an extreme day around Feb 29 carries 11–18% of the sum of squares).
  2. Days with anomaly_std exactly 0 (value = climatology = 0): arco-make's z is 0/0 = NaN there and skipped, the
     store's is 0 and counted, so the new values are smaller (0.65–0.9). Sea-ice variables (`siconc`, `sithick`,
     `usi`, `vsi`: 37–42% of their finite points > 5% apart), the five wave variables (11%: ARCO-OCEAN's `masked_fill`
     wrote 0 where WAVERYS has no waves, under sea ice, inside the static `waverys_mask`), `dis24` (12%), `so` at
     levels 45–47 (130 points), `so_bottom` (31), `lsm` (332).
  3. Constant series with a defined z-score (`z` and `lsm`, ERA5 fields constant in time; 9–10 deep `so` points): the
     climatology and anomaly_std differ from the value by float32 rounding, so z is a constant ratio of rounding
     errors (about ±1); the copy has exactly 0 (590,566 `z`, 143,162 `lsm` points), the recomputation NaN. The
     standardized `z` and `lsm` themselves are such rounding noise (0, ±1, ±1.41), not geopotential or land fraction.
  4. Statistics undefined on all days at points with data on some days: copy NaN, recomputation finite (the store
     filled climatology with 0, anomaly_std with 1, so z is the raw value). Wave variables outside the static
     `waverys_mask` (version 202311 bathymetry; the dynamic fields are 202411): 319 points with data only on
     1993-01-01 (48–80°N; 268 NaN mismatches for `swh`, 191–319 for the other wave variables), plus 82 coastal points
     with data only from 2013-01-01 (50 every day, 32 intermittently; after 2013 the daily NaN count of the wave
     fields varies, before it equals the static land count exactly), which are finite in both but ~0.6 of the copy.
  The four target variables (`thetao`, `so`, `uo`, `vo`), `zos`, ERA5 forcings other than `z`/`lsm`, `tp`,
  `thetao_bottom` only have cause 1 (and the few `so` points of causes 2–3).
- Conventions for the standardized store and tendency_std (decided and implemented on 28 Oct 2026, commit 5b7026c:
  `DownloadConfig.masks`, `static_variables`, `equal_tolerance`, `reference_period`, `TendencyStdConfig.zero_inflated`,
  `training.loss_masks.get_loss_masks`, per-variable `Mask` and losses). The stores, their SquashFS images and
  tendency_std in `$FSCRATCH/graphcast/data/anomalies` were recomputed with them on 28 Oct 2026 (see Outputs); the
  anomaly_std floors take ~2 min to compute:
  1. Feb 29 is kept, standardized with Feb 28's climatology and anomaly_std (they vary smoothly), and its differences
     count in tendency_std (as now; arco-make's copy dropped them).
  2. `z` and `lsm` are static: excluded from climatology/anomaly_std, min-max normalized to 0–1, no tendency_std.
     They should be constant; ARCO-OCEAN has glitches: `z` changes on 2022-10-01 at the two polar rows (lat ±90, all
     1440 longitudes, ~6×), `lsm` differs on 1998-05-04 and 2014-04-05 at 532 points (18–24°S). Take a glitch-free
     day.
  3. Wave variables under sea ice are 0 (already so inside `waverys_mask`, via ARCO-OCEAN's `masked_fill`).
  4. Values equal to the climatology within a relative tolerance, `|x − c| ≤ 4·eps·max(|x|, |c|)` (float32 eps), have
     a z-score of 0 whatever the anomaly_std (constant series such as deep salinity, zero river discharge; without it
     z is a ratio of rounding errors, e.g. ±1).
  5. Anomaly_std floor, per variable (and level): its smallest positive in-sample value inside the mask, so in-sample
     z-scores (and the heavy tails of `dis24`, `so`, `tp`) are unchanged (until 17 Dec 2026, |z| outside 1993–2023 was
     also capped at the variable's in-sample maximum, `reference_period`: removed, z is written as it is). Smallest positive values: `siconc` 4e-12, `dis24` 1.5e-11, `sithick`
     8e-11, `tp` 1.5e-8, `so_bottom` 2.7e-6, `so` (level 49) 1.4e-5, `swh` 2e-5; ERA5 forcings ≥ 0.04; `uo`/`vo` at
     level 49 are 0 at all 16,664 sea points.
  6. A point whose series is constant (after 4) has tendency_std 0, and is excluded from the loss for that variable
     (no clipping of tendency_std); predictions there keep the input value (also outside the masks, where it is 0).
  7. (Gone with the sea ice, 17 Dec 2026.) Sea-ice variables (`siconc`, `sithick`, `usi`, `vsi`): tendency_std is the std of the non-zero differences only
     (their differences are zero-inflated), with no minimum number of them.
  8. Data outside their source's static mask are 0: GLORYS `glorys_mask` (3D for `thetao`, `so`, `uo`, `vo`; level 0
     for `zos`, sea ice, `thetao_bottom`, `so_bottom`), WAVERYS `waverys_mask` (`swh`, `mwp`, `mwd`, `usd`, `vsd`),
     GLOFAS `glofas_mask` (`dis24`); ERA5 has no mask. Wave values that are 0 inside the GLORYS mask (different grids)
     are accepted. GLORYS values outside the 3D mask (6,315 points at level 10, 13,206 at level 40, close to the
     neighbouring sea) are not relevant and become 0. Raw values outside the masks today: sea-ice variables are 0;
     `glorys_deptho` 0 or NaN (and 3 points ≤ 1.3e-7); `waverys_deptho` 0; `uparea` NaN (min-max over the mask maps
     its smallest river point to 0, like land).
  9. Loss masks per target variable and level, replacing the single surface mask: today `Mask` and
     `losses._mean_preserving_batch` broadcast the 2D surface `glorys_mask` over all levels and variables, so land
     below the surface of ocean columns is in the loss (targets 0, tendency_std NaN → 1) and is predicted, and the mean
     counts masked points as zeros. Plan: mask = grid mask ∧ `tendency_std > 0` (zero outside masks and at constant
     points by 6 and 8); per-variable masks in `losses`, averaging over valid points per level before depth weights;
     residuals divided only where tendency_std > 0; `Mask` per variable, keeping the input at excluded points. Targets
     are the ocean variables.
  Normalization statistics over 1993–2023 include the validation years (2019-07 to 2023-12), not the test period
  (2024-01 to 2026-06, since 17 Dec 2026): accepted.
- **ARCO-OCEAN v2 variables** (17 Dec 2026, PR "arco-ocean-v2-variables"; maintainer's answers): v2 renamed and dropped
  variables (`mslp` for `msl`, `deptho` for `glorys_deptho`, `sivol`, `usic`, `vsic` for the sea ice; no waves,
  rivers, bottom fields, `uparea` or masks other than `seafrac`), has 49 levels, values NaN exactly where `seafrac`
  is 0, and `z`, `lsm` without time. What changed in the conventions above:
  - **Sea ice is dropped** (`siconc`, `sivol`, `usic`, `vsic` stay in the dataset, not in the store): with it
    `TendencyStdConfig.zero_inflated` (7) is gone, and the wave rules (3) and the GLOFAS/WAVERYS masks (8) are moot.
  - **Masks are `seafrac > 0`** (8): one mask, `masks = {seafrac = [thetao, so, uo, vo, zos, deptho]}`; a partly sea
    cell is sea. `_as_bool` takes every mask where it is positive (NaN false), no threshold setting.
  - **`static_variables` is gone** (2): `z` and `lsm` are static in v2 (still min-max normalized, like `deptho`).
  - **`variables`** selects what the store holds (the shipped config: the ocean state, seven ERA5 forcings, `deptho`,
    `seafrac`, `z`, `lsm`, `areacello`, `volcello`, and `tp` since the next PR); the variables of the masks and of the
    encodings below must be among them (validated). Without it every variable is written, and those without
    statistics fail.
  - **The cell geometry is kept** as published: `unnormalized` static variables are written as they are, not min-max
    normalized (`seafrac`, `areacello` in m², `volcello` in m³, for the area and volume weights of a later PR), and the
    store keeps the dataset's coordinates, the bounds `lat_bnds`, `lon_bnds`, `depth_bnds` (dimension `bnds`)
    included; training ignores them (`select_levels` selects `depth_bnds` with the levels). At 1° `areacello` is
    finite everywhere (land too), `volcello` 0 on land, `deptho` 0 on land (19,832 cells).
  - **The v1 stores no longer train:** the shipped training configs (and with them `train.slurm`, `mesh_study.sh`
    and JUBE) name v2's variables, while `clusters/jupiter/.env` and JUBE still point at the v1 stores, until v2
    stores are written on JUPITER (KeyError on `mslp`, `deptho`, `seafrac`).
  - **One layout, Zarr v3 lexicographic** (`zarr_v3_lexi.toml`): `zarr_format` and `subchunk_order` are gone from
    `DownloadConfig` with `zarr_v2.toml`, `zarr_v3_colexi.toml` and the transpose codec (the benchmarks of 29 Oct
    2026 found the layouts within a few percent). The mask and tendency_std keep `zarr_format` (default 2).
- **Forcing encodings** (17 Dec 2026, PR "forcing-encodings"; maintainer's answers: no factor on `tp_wet`, night
  threshold 1e4, flat settings), from the v2 plan's analysis of the 1° statistics (untracked
  `moby-dick-arco-ocean-v2-plan.md`, 3.3):
  - **`tp` as a hurdle** (`DownloadConfig.hurdle = {tp = 0.001}`, at most one variable; the threshold is that of
    v2's statistics, 1 mm, stated in their attributes' text only): v2's `climatology.tp` and `anomaly_std.tp` are over
    wet days (tp ≥ 1 mm, NaN in bins without any) and `probability/wet_day` (group `probability_group`, variable
    `wet_day_probability`) is their probability. The store gets `tp_wet` = 1{tp ≥ τ} − p (in [−1, 1], std 0.41 at
    1°; no factor, and no division by √(p(1 − p)), which reaches 23 where p is small) and `tp` = Φ⁻¹(F(tp − τ)) on
    wet days, F the Gamma distribution fitted by moments (shape (m/σ)², scale σ²/m, m = c − τ), 0 on dry days and
    where c is NaN, σ ≤ 0 or m ≤ 0 (`standardize.gamma_normal_score`; no clip). Computed with `scipy.special.ndtri_exp`
    of the log of `gammainc` below the median and minus that of `gammaincc` above; these (like scipy 1.18's
    `gamma.logcdf`/`logsf`, logs of the CDF and SF) underflow beyond about 700 scale units, or for an excess near 0
    with shapes ≥ 1, so the leading terms k log x − lnΓ(k+1) and (k−1) log x − x − lnΓ(k) replace them there: finite
    for every positive excess, equal to the `norm.ppf`/`isf` form wherever that is finite (tests). In blocks of 2²²
    values, in float64 for the wet days with a distribution only: a first version on whole shards with
    `scipy.stats` took 3.6 GB above the inputs and 76 s per 32 days at 0.25° (about 29 GB per 256-day Dask task),
    the blocked one 0.1 GB and 18 s (about 0.55 µs per value, 2 core-hours for the record), with equal scores (the 1°
    check, bit for bit). Drizzle below 1 mm is lost.
  - **Night rule** (`zero_below_climatology = {ssrd = 1.0e4}`): z = 0 where the climatology is below 1e4 J m⁻² (a
    daily mean of 0.12 W m⁻²; 7.4 % of the 1° cell-days, polar night, where `ssrd` and its σ are numerical noise and
    z had a std of 0.9). Not combinable with `hurdle` (validated).
  - **TOA** (`[toa]`, `ToaConfig`: `name` `toa_incident_solar_radiation`, `scale` 1361 × 86,400 = 1.17590·10⁸ J m⁻²,
    values in [0, 0.45]): written into the store by the downloader (time, lat, lon; one Dask chunk per shard), not
    standardized, as the sum over [time, time + 1 day), the window of ARCO-OCEAN's daily sums stamped at 00:00, with
    ERA5's TSI (`solar_radiation`, table 1951–2034), by the trapezoidal rule over 96 bins of 15 minutes
    (`windows.TOA_INTEGRATION_BINS`): against 30-second bins the error is at most 1.2e-4 of the scale (360 bins
    1.4e-5, 24 bins 1.8e-3), below the bfloat16 resolution of the values, and a day at 0.25° takes 0.22 s on bjoe (360
    bins 0.6 s, about 2 h for the record). The data pipeline uses the stored variable (`add_tisr_var` returns when it
    is in the window); without it, `add_tisr_var` and `extract_inputs_targets_forcings` compute it with the same
    function (`windows.toa_incident_solar_radiation`, default `ToaConfig`; before, a window ending at the timestamp,
    1 h by default, in J m⁻²). `solar_radiation.get_toa_incident_solar_radiation_for_xarray` was removed (unused).
    `moby-dick standardize` sets JAX's platform to the CPU (`clusters/jupiter/.env` exports `JAX_PLATFORMS=cuda`, and
    `data.sh` starts the container without GPUs, where JAX fails instead of falling back).
    Window checked at 1° (5 days in February and September 2020): `ssrd` > TOA where TOA > 1e5 J m⁻² never with the
    same day's window, 370–566 cell-days with the day before or after in September; below 1e5 J m⁻² (the polar-night
    edge) some cell-days exceed it, likely cell means against TOA at the cell centre.
  - The rules and constants are recorded: thresholds and comments in the variables' attributes (TOA: `scale`), every
    rule in the store's `history`. The shipped training configs add `tp`, `tp_wet` and `toa_incident_solar_radiation`
    to the forcings. `standardize(dataset, climatology, anomaly_std, probability, configs)`: the probabilities are
    read only with `hurdle`.
- **Periods and splits** (17 Dec 2026, PR "periods-splits"; maintainer's answers: a test period, `tendency_std` over
  the training years, `train_end`/`validation_end`, no `tendency_std` floor before measuring it):
  - `[grain_dataset]` `train_end` (was `split_date`, no alias; a date, inclusive) ends the training windows and
    `validation_end` (optional, inclusive) the validation windows, which start the day after `train_end`; the days
    after it are a test period that neither reads. Shipped: train ≤ 2019-06-30, validate 2019-07-01 → 2023-12-31,
    test 2024-01 → 2026-06 (outside the statistics' period, in GLORYS's interim production). Windows lie entirely in
    their period (`StandardizedAnomalySource` slices the store by dates).
  - `TendencyStdConfig.period`: see "tendency_std" above; `variables` = the targets in the shipped config.
  - **Small values of tendency_std, measured before deciding on a floor** (1°, 2018 only, the five targets; script in
    `scratch/claude-work/ee403142-74a9-4412-a651-a4d81d21e8b1/v2-prD/`): `zos`, `uo`, `vo` and the upper levels of
    `thetao` and `so` stay above 0.01 (smallest 0.013–0.13); deep `thetao` and `so` (levels 20–48) go down to 3–8e-4,
    with 10–50 % of their sea points below 0.01 (deep water changes little from day to day against its anomaly_std:
    slow, not noisy). Exactly 0 (constant series, out of the loss): 8 surface and 3 level-20 points of `uo`/`vo`.
    Series whose one-step differences are mostly exactly 0 (the risky case: rare jumps over a small std) are few:
    2–8 points per level of deep `so`, none elsewhere. No floor set (decision pending on these numbers).
  - No cap on z (`DownloadConfig.reference_period` and its test are gone; convention 5): z after 2023 is written as it
    is; the anomaly_std floor stays (it keeps z finite where σ = 0). The tails are to be checked on the first stores.
  - `training.validation.get_climatology_ref` (used only by its tests) looks the climatology up by
    `climatology_index` in time bins 0–364, as published (before, by a `dayofyear` dimension 1–366).
- **1° smoke test of the v2 stack** (17 Dec 2026, bjoe, the code of #35; scripts and logs in
  `scratch/claude-work/ee403142-74a9-4412-a651-a4d81d21e8b1/smoke/`, data in `data/arco_ocean_v2/smoke/`): the mask
  (3.5 s), `uniform_200km` with it (53 s; 76,533 vertices; 2,010 of the 45,328 1° grid points, 4.4 %, too far from
  the mesh to be decoded), January 2020 with the shipped config (7.4 min, 6.6 GB peak, 1.0 GB), tendency_std
  over 2020-01-01 → 01-24 (5 s), and 30 CPU training steps of a `demo_5000` derivative (latent 32, 2 steps, 1.2 s per
  step, 7.6 GB peak; validation loss 0.159 → 0.149 → 0.149 at steps 9, 19, 29; the saved model loads). Training
  outside Slurm needs a runner that initializes `jax.distributed` with one local process first, as
  `tests/test_training_run.py` does (`smoke/train_local.py`).
  **z after 2023 (5 days of January 2025 against January 2020, uncapped):** the atmosphere, `zos` and `tp` stay in
  range (max |z| ≤ 7.4); the ocean's 3D variables shift at every depth, more with depth: the share of |z| > 3 goes
  from 0.3–0.6 % to 1–9 % (`thetao` 9 % at 2,900 m), mean |z| +15–50 %, max |z| 82 (`so`), 43 (`uo`), 37 (`thetao`,
  `vo`), 2,300 / 560 / 1,400 / 1,600 values above 10 (5 / 0 / 18 / 6 in all of January 2020), 196 of the `so` ones in
  cells with `seafrac` < 0.1. Drift beyond the 1993–2023 normal (and maybe GLORYS's interim production): the test
  period's inputs are out of distribution at depth; to be measured over the whole record before deciding on caps or
  a trend correction (TODO.md).
- **Residual connection was disabled from 27 Mar to 28 Oct 2026** (commit 21edee5): `normalization.InputsAndResiduals`
  (since split into `InputNormalization` and `OutputNormalization`) took its residual branch only
  `if self._residual_locations is not None`, always `None`, so training predicted the standardized targets directly and `tendency_std` was loaded but unused; models trained in that period are direct
  predictors. Fixed on 28 Oct 2026: the branch tests `_residual_scales` (residuals when `tendency_std` is given, direct
  prediction otherwise, as the docstring says; `tests/test_predictors_normalization.py`). Experiment (28 Oct 2026,
  `exp_src` in
  claude-work, `GRAPHCAST_EXP_RESIDUALS`): direct vs residual without output normalization vs residual /
  tendency_std, 2000 steps each, with the state error (z-score units) of predictions, persistence and climatology
  logged per step. Results (state error / persistence, steps 1900–2000): direct 0.56, residual unscaled 0.51,
  residual / tendency_std 0.53; all learn. Per variable, direct prediction does not beat persistence for `thetao`
  (1.12) and `so` (1.18), slow variables whose daily changes are near the bfloat16 resolution of the full state;
  residuals do (unscaled 0.88 / 0.96, normalized 0.83 / 0.92). Unscaled residuals do best on `uo`/`vo` (0.43),
  normalized ones on `zos`, `thetao` and `so`: output normalization moves capacity to slow variables. One seed,
  2000 steps, 10 levels.
- Vertical coordinate: z-levels with per-variable, per-level loss masks for now. Sigma coordinates (all levels valid
  sea, depth varying per column) would avoid loss masking and are to be reconsidered later. They would need: a sigma
  level definition (number, stretching, whether the top follows the free surface `zos`); GLORYS level bounds (only
  centres are in the data) for conservative remapping and partial bottom cells; a bottom condition for `uo`/`vo`
  (`thetao_bottom`/`so_bottom` exist, no velocity bottom values); a rule for shallow columns with 1–2 z-levels;
  standardizing before (interpolate z-scores, cheap) or after (recompute climatology/anomaly_std on sigma levels)
  remapping; the inverse remapping for evaluation on z-levels. In the model: the depth of each level becomes a 2D
  (3D with `zos`) feature next to the bathymetry (`glorys_deptho`), and loss level weights come from layer
  thicknesses H·Δσ instead of the 1D `depth` coordinate.
- Training data path: `data.stores.get_dataset` opens the store lazily with xarray-tensorstore and selects
  `task.levels` (`data.source.select_levels`); `StandardizedAnomalySource` stores only the path, levels, its dates
  and
  `dataset.io_threads` and reopens the store in each process (`__getstate__` drops it), so Grain workers never pickle
  TensorStore objects. A window is read with `xarray_tensorstore.read(...).compute()`. `tendency_std` and the mask
  are small and stay on `xarray.open_dataset`. Grain workers return shared-memory arrays (`xarray_jax.unwrap` to get
  the numpy array; xarray operations reject them), and tests that use Grain must call `flags.FLAGS.mark_as_parsed()`
  (absl), as the CLI does.
- Equivalence (28 Oct 2026): training samples (inputs, targets, forcings after extraction) of the new pipeline on
  `zarr_v2` are bit-identical to those of the old pipeline on the raw local copies (3 samples, 112 arrays); the mask
  equals the old `get_surface_mask` result (693,039 ocean points of 721 × 1440). Samples took 0.08–0.16 s on a login
  node with 16 I/O threads.

- Entry points: `scripts/data.sh` is portable (inherited environment, `APPTAINER_IMAGE` defaulting to
  `PROJECT_DIR/moby-dick.sif`); `clusters/jupiter/slurm/data.slurm` sources `clusters/jupiter/.env` (or
  `--env-file`) and runs it. Paths are CLI arguments; the TOML holds settings only (Zarr format, v3 shard sizes,
  order of chunks within shards, Blosc, `num_workers` Dask threads, `io_threads` TensorStore concurrency).
- **Permanent copies** (3 Nov 2026), in `$PROJECT/data` (`/e/project1/e-dev-2026d09-119/data`; provenance and
  restore commands in its `README.md`):
  - `arco-ocean/{dataset,climatology,anomaly_std}`: raw ARCO-OCEAN as zarr v3, shards of 8 days × 50 levels,
    lexicographic. Converted from the zarr v2 copies on 21 Oct, and verified equal to them array by array on 3 Nov.
  - `anomalies/{zarr_v3_lexi,tendency_std,glorys_mask}`: copied from fscratch and verified (empty `rsync` dry run,
    identical windows).
  - **Working copies** for training and benchmarks stay on fscratch. `$FSCRATCH` purges files not modified or
    accessed for 30 days (and empty directories after 3 days; JUPITER user documentation): restore them from
    `$PROJECT/data` with `rsync` (8 parallel `rsync` on a login node: about 2.6 GiB/s).
  - The other copies in `$PROJECT` were deleted on 3 Nov 2026:
    - `zarr_v2` (raw zarr v2 plus the arco-make tendency_std);
    - `zarr_v3/tendency_std`;
    - `squashfs` (images of the raw data);
    - `graphcast_backup`;
    - `graphcast/data/dataset` (except `glorys12_static_res-0p0625_levels-10`, the bathymetry of the `bathymetry_*`
      and `lambrechts` mesh configs) and `graphcast/data/stats` (2025, 10 levels).
- Inputs (since 17 Dec 2026, ARCO-OCEAN v2): Icechunk repositories, `s3://ogs-arco-ocean/historical/res=<res>`
  (the dataset, at the root) and `s3://ogs-arco-ocean/statistics/res=<res>` (groups `climatology`, `anomaly_std`,
  `probability`; `DownloadConfig.climatology_group`, `anomaly_std_group`), `res` = `0p25`, `0p5` or `1p0`, read
  anonymously in `s3_region` (a setting of `DownloadConfig` and `MaskDownloadConfig`, default
  `eu-south-1`: the S3 client needs a region, and fails without one where the environment sets none), or local copies (an S3 prefix copied object by object is a local repository). Each
  has one branch, `main`, and no tags on 17 Dec 2026; the repositories keep 2 versions. `--dataset-ref` and
  `--statistics-ref` (default `main`) take a branch, a tag or a snapshot id; the outputs record `input_dataset`,
  `input_statistics` and their `_snapshot` ids in their attributes (the mask too; tendency_std keeps those of its
  store). `DownloadConfig.period` (inclusive dates) standardizes part of the record. Before then the inputs were the
  v1 consolidated Zarr stores (`s3://ogs-arco-ocean/{datasets,climatology,anomaly_std}/res=0p25`, local copies in
  `/e/fscratch/e-dev-2026d09-119/ogs-arco-ocean-50{,_climatology,_anomaly_std}` and `$PROJECT/data/arco-ocean`),
  which the downloader no longer reads.
- Reading: the inputs with zarr-python and Icechunk (`xr.open_zarr(session.store, group=..., consolidated=False,
  mask_and_scale=False, chunks=None)`, lazily indexed, without Dask: `standardize` chunks them as written; with
  `chunks={}` a Dask chunk is a Zarr chunk, one day and level in v2, and the v3 shards, which follow the Dask chunks,
  would hold one level): masks stay integers (cast, not normalized), float masks (`seafrac`) are True where non-zero
  and not NaN; `_FillValue` is dropped from the attributes of the undecoded variables (a NaN fill became the fill
  value of the boolean mask store, so that every sea point read as missing); xarray decodes `time` to datetime64 (no
  cftime). The standardized store (compute-tendency-std, a local path, training) with xarray-tensorstore
  (`open_zarr(..., context=, mask_and_scale=False, consolidated=True)`). Until 17 Dec 2026 the inputs were read with
  xarray-tensorstore too, metadata through fsspec.
- Writing: `to_zarr(compute=False)` writes metadata and coordinates, then `dask.array.store` into TensorStore arrays
  (`zarr3` driver, `lock=False`). Dask chunks are shards (8 timesteps with depth, 256 without), with an explicit
  `ShardingCodec`; chunks are one timestep and level, in lexicographic order within a shard (by time, then depth).
- Chunk order within v3 shards (until 17 Dec 2026): colexicographic (by depth, then time) was a `transpose` codec (time
  and depth swapped) before the `ShardingCodec`. TensorStore filled shards in lexicographic order of the transposed
  grid and still read single chunks, while zarr-python read whole shards of such arrays ("Combining a
  `sharding_indexed` codec disables partial reads"). Morton order (zarr-python writer only) was dropped: 2 h to write,
  no faster to read. Only the lexicographic layout is left.
- Leap years: `data.calendar.climatology_index` maps Feb 29 to Feb 28's climatology and later days back by one (the old
  `_handle_leap_years` gave Feb 26 and 27 the same day).
- S3 credentials: none for the inputs since 17 Dec 2026 (public, read anonymously). Until then they came from the
  environment, never from configs (profiles are user-specific): on JUPITER `AWS_PROFILE=xarray-s3-writer` (a
  `credential_process` with `aws_signing_helper` in `~/.local/bin`, which `scripts/download.sh` put on the
  container's path), or `FSSPEC_S3_ANON=true`. The default profile is an expired `aws login` session
  (`LoginRefreshRequired`). TensorStore cannot run a `credential_process`, so `get_aws_credentials` (removed with the
  v1 inputs) resolved the keys with botocore and exported them. URLs in the training settings are still read through
  fsspec (s3fs, with `botocore[crt]` for `aws login` sessions) or TensorStore's default credential chain.
- TensorStore auth: `aws_credentials` is a context resource (`ts.Context({"aws_credentials": {"type": ...}})`, passed
  to `xarray_tensorstore.open_zarr(..., context=...)`); types `default` (environment → `~/.aws/credentials` profile →
  web identity → IMDS, then anonymous), `anonymous`, `environment`, `profile`, `imds`, `ecs`; no key fields in specs.
  Concurrency is set by the `data_copy_concurrency`, `file_io_concurrency` and `s3_request_concurrency` resources.
- Dependencies added: `xarray-tensorstore`, `fsspec`, `s3fs >= 2026.9.0` (without the bound, pip falls back to s3fs
  0.4), `botocore[crt]` (for `aws login` sessions); `icechunk` (17 Dec 2026, 2.4.2 on the laptop: the inputs; the
  image must be rebuilt).
- Verification: `tests/` compares the downloader and the dataloader with a direct reference computation on synthetic
  data (`tests/conftest.py`); throwaway scripts compared real subsets (20 days around 29 Feb 2020, local and S3 inputs) and windows of the full stores (agreement
  within 1e-6).
- Full 10.5 TB (5.1 TB on disk) on booster nodes: v3 lexicographic 34 min and v2 2 h (three jobs at once), v3
  colexicographic 32 min alone; login node (use 8 Dask and 16 I/O threads): v3 lexicographic ~1 h. Outputs (28 Oct
  2026, with the conventions above; three booster jobs at once: `zarr_v2` 2 h 4 min, `zarr_v3_lexi` 54 min,
  `zarr_v3_colexi` 60 min; identical to an in-memory standardization over windows with Feb 29):
  `/e/fscratch/e-dev-2026d09-119/graphcast/data/anomalies/{zarr_v2,zarr_v3_lexi,zarr_v3_colexi}`, `tendency_std`
  (from `zarr_v2`, 31 min on a booster node; 25 variables, finite, 0 outside the masks) and the mask `glorys_mask`
  (from the local raw copy with `configs/download/mask.toml`, 9 s). The earlier stores (including the morton
  `zarr_v3`) and the arco-make tendency_std copy are incompatible with the conventions and were deleted (the copy
  remains in `/e/scratch/training2647/graphcast_data/zarr_v2/tendency_std` and on S3).
- Training check (28 Oct 2026, job 2568724, 60 steps, 1 node): residuals / tendency_std with per-variable loss masks
  train (loss 0.73 → 0.49, every target variable −30–40%); data wait 0.021 s, compute 0.385 s per step; XLA memory
  49.2 GiB per GPU (47.1 GiB with the single mask: per-variable masks are larger arrays).
- Training check at 50 levels with the `production_run.toml` (then `full.toml`) variables (29 Oct 2026, job 2576513, 60 steps, 1 node, 4 Grain
  workers x 2 threads): loss 0.259 → 0.146; volume variables report ~0.03 (level-weighted), surface ones 1.0–2.1, and
  with the 0.02 weights both groups contribute about equally (0.14 / 0.12). Data 0.041 s, compute 0.397 s per step
  (10 levels: 0.385 s); XLA memory 54.2 GiB per GPU; MaxRSS 18 GB per task.
- Mesh × message passing study (29–30 Oct 2026, `runs/mesh_msg/REPORT.md`, copy in
  `docs/jupiter-hackathon/results/mesh_msg-2026-10-29`):
  - **Setup:** demo_5000 (8 nodes, 5000 steps ≈ 17 epochs), 5 meshes × 8/12/16 steps × 2 seeds, 384 node-h.
  - **Validation loss falls along both axes:** coarse × 8 0.0907, 50 km × 16 0.0818 (−9.8 %, 1.40 s per step),
    40 km × 16 0.0805 (−11.2 %, 3.10 s with edge chunks). Neither axis has saturated.
  - **Noise and overfitting:** seeds differ by under 0.6 %. No overfitting: the minimum is at the last step in all
    runs, and the validation–training gap is 0.010–0.012 in every case.
  - **zos needs reach** (steps × spacing): +9.6 % at 40 km × 8, +0.6 % at 40 km × 16. The other fields gain with
    resolution: sea-ice thickness −28 %, currents −14 % at 40 km × 16.
  - **Value:** at equal cost more steps beat a finer mesh (50 km × 16 beats 40 km × 12).
  - **Next:** 20–24 steps on 50 km and 35 km × 12.
- Icosahedral multi-mesh vs ocean mesh (8 Nov 2026, `docs/jupiter-hackathon/results/ico_vs_ocean-2026-11-08`, detailed
  version https://claude.ai/artifact/Bm8DGCiTHcJhL7k9AR5Lwg; jobs 2765280–2765287, 78 node-h):
  - **Setup:** the mesh study's protocol (demo_5000, 2 seeds) on `icosahedral_6` × 16 (GraphCast) and × 8, 50 km × 16
    and 120 km × 8, baselines rerun with the current code.
  - **The ocean mesh wins:** validation loss 120 km × 8 0.0838, icosahedral × 8 0.0837, 50 km × 16 0.0752 (−10.2 %),
    icosahedral × 16 0.0826 (−1.4 %), i.e. 9.8 % worse than 50 km × 16, a gap stable from step 2500.
  - **Only `zos` gains** (−16.7 % against 50 km × 16, from edges up to 7,076 km: the processor's diameter is 14 hops,
    against at least 515 on the 50 km mesh); the other targets are 10–31 % worse (sea-ice thickness +31 %). 23 % of the
    icosahedral nodes are over land; its 31,371 ocean-connected nodes match the 120 km mesh, which it equals on local
    fields. 8 → 16 steps gain only 1.3 % on it.
  - **Cost:** icosahedral × 16 0.78 s per step and 55 GiB, against 1.40 s and 74 GiB.
  - **Next:** long-range edges on the ocean mesh (hierarchy merged into the 50 km processor); icosahedral M7 for a
    resolution-matched comparison.
  - **Rerun on 12 Nov 2026** (current code and meshes: two-way edges, new encoder radius, Black Sea, seamsh
    v0.6.0+fork; study `ico_vs_ocean_v060`, jobs 2864519–2864527, 75.5 node-h): 120 km × 8 0.0833, icosahedral × 8
    0.0838, 50 km × 16 0.0746, icosahedral × 16 0.0826: icosahedral × 16 is 10.7 % worse than 50 km × 16, better only
    for `zos` (−16.0 %); the ocean cases gained 0.6–0.8 % since 8 Nov, the icosahedral ones nothing.
  - **The baselines are ~8 % better than in the mesh study** (120 km × 8 0.0907 → 0.0838, 50 km × 16 0.0818 → 0.0752;
    same config and validation windows), most likely from the edge-direction fix of 6 Nov (`0473751`, not ablated):
    do not compare runs from before 6 Nov with later ones.
- Lambrechts vs uniform meshes (13 Nov 2026, `docs/jupiter-hackathon/results/lambrechts_vs_uniform-2026-11-13`; study
  `lambrechts_vs_uniform`, 146.6 node-h): the protocol of the mesh study at 16 message passing steps, seamsh
  v0.6.0+fork meshes. Uniform meshes (200 to 50 km, new configs `uniform_200km`, `uniform_150km`) follow valid loss =
  0.153 · N^−0.060 within 0.6 %. The coast- and depth-refined `lambrechts*` meshes are worse at equal node count:
  mini +1.1 %, coarse +1.5 %, full `lambrechts` (116k nodes, 25–30 km on shelves and coasts, up to ~200 km offshore)
  +9.7 %, i.e. 10.6 % worse than uniform 60 km at the same step time, and worse than uniform 120 km × 16; only `zos`
  gains (−4.7 %), currents and sea-ice thickness lose 14–18 %. The uniform 50 km × 16 stays the configuration to use.
- SquashFS images for the dataloader benchmarks, on the same filesystem as the stores (fair comparison):
  `$FSCRATCH/graphcast/data/anomalies/squashfs/{zarr_v2,zarr_v3_lexi,zarr_v3_colexi}.sqsh`, written on a login node
  by `mksquashfs.sh` there, with the settings of the earlier raw-data images (deleted on 3 Nov 2026) (from
  `~/.bash_eternal_history`): `mksquashfs SRC DST.sqsh -noappend -no-xattrs -noI -noD -noF -b 1M -comp lz4 -progress`
  (uncompressed, as chunks are already Blosc-compressed; 1 MB blocks, the first tries used 4 KB), plus `-mem 32G` on
  login nodes: the default working memory (25% of RAM) equals the 143 GiB per-user limit, and a first run writing
  fscratch → fscratch at ~4 GB/s was killed at 69%. With `-mem 32G` (28 Oct 2026, `jpbl-s02-04`, about 18 GB used, no
  OOM kill): `zarr_v3_lexi` 13 min, `zarr_v3_colexi` 14 min (5.55 TB each, 25,891 entries), `zarr_v2` 159 min (5.52 TB,
  2,525,068 entries: the file count, not the size, sets the time); entry counts equal the sources'. `scripts/train.sh`
  binds `.sqsh` files under `/data` like directories (`image-src=/`); windows read through the bound images are
  identical to those of the directory stores.

### I/O measurements for the dataloader refactoring

Preliminary (27 Oct 2026, login node with a 20-core quota, short runs, throwaway scripts):
- S3 (`s3://ogs-arco-ocean`, eu-south-1, zarr v2 with one ~4 MB chunk per day and level), 13 GB of `thetao`:
  TensorStore's `s3` kvstore reaches ~4.7 GB/s with `s3_request_concurrency` 256–512 (3.1 GB/s at 128), using ~6 cores
  and ~2× the data in RSS; signed and anonymous reads are equally fast. zarr-python + s3fs stays at ~0.29 GB/s whatever
  the concurrency or Dask chunks.
- xarray-tensorstore on the anomaly stores, one random sample of 3 days × all time-dependent variables (2.78 GB at 50
  levels, 0.78 GB at 10); opening takes 1–2 s and 0.15 GB:

  | Store | ts, 4 threads | ts, 16 threads | ts, 64 threads | zarr-python, 8 threads | ts, 16 threads, 10 levels |
  |---|---|---|---|---|---|
  | v2 | 0.73 s | 0.22 s (12.7 GB/s) | 0.20 s | 1.25 s | 0.07 s |
  | v3 morton | 0.70 s | 0.23 s | 0.23 s | 1.74 s | 0.09 s |
  | v3 lexi | 0.79 s | 0.32 s | 0.22 s | 1.55 s | 0.10 s |

  Threads are the `data_copy_concurrency` and `file_io_concurrency` limits. RSS after a read is about the sample plus
  0.4–1.2 GB with 4–16 threads, plus 1.6–2.8 GB with 64 threads (peak at most 0.4 GB higher); zarr-python takes about
  the sample plus 0.2 GB (peak plus 0.4 GB). xarray-tensorstore is 5–8× faster than zarr-python; v2 is slightly faster
  than v3.
- v3 lexicographic vs colexicographic (same sample, 16 samples × 2 runs): 50 levels 0.26 vs 0.19 s (16 threads) and
  0.21 vs 0.16 s (64 threads); 10 levels 0.06–0.07 vs 0.06 s. Colexicographic is not slower (unexpectedly faster at 50
  levels, as a 3-day sample is one contiguous range per shard in lexicographic order; the store was written hours
  later, so the page cache may differ): check again in the dataloader benchmarks.
- Blosc on anomaly chunks (single core): lz4 clevel 1 with byte shuffle compresses 1.89× and decodes at 1.46 GB/s;
  bitshuffle 1.71× and 0.74 GB/s (not worth pursuing); zstd clevel 1 with byte shuffle 2.01×, decode 1.01 GB/s,
  encode 0.49 GB/s.

## Architecture

**Code layout** (16 Dec 2026, PR "subpackages"; the README's "Code layout" lists the packages): `mobydick` is split
into `cli` (the click group, commands imported lazily from the `COMMANDS` registry; `cli.options` the logging option),
`config` (`read_configs`), `task`, `geometry` (`gis`, `basis`, `grid`), `graphs` (`mesh`, `icosahedral`,
`connectivity`, `pruning`, `model_graphs`, `graph_store`), `meshing` (GPL extra), `graph_statistics`, `data`, `gnn`,
`predictors`, `leviathan`, `models`, `training`, `xarray_utils` and `plotting`. Every package with settings has a
`config.py` (pydantic models with `extra="forbid"`, no shared base class; `ReadConfig` and `NamedOptaxConfig` forward
their extra keys) that imports only other `config.py`, every package with commands a `commands.py` (thin click
commands). Rules, checked by `tests/test_dependencies.py`: `geometry`, `graphs`, `graph_statistics` and `meshing`
load no JAX; `data` imports no model, graph or training code (its functions take their settings sections); `graphs`
no `data`; only `meshing` (not its `config`) imports gmsh and seamsh; `mobydick.cli`, `mobydick.meshing.config` and
`mobydick.graphs.graph_store` load no JAX, Grain or Orbax. The notebooks still import the old module paths
(`mobydick.mesh_graph`, `dataloader_utils`, …) until their own refactoring.

**Configuration.** Training is driven by a TOML file (`configs/training/production_run.toml`, the best configuration:
50 km mesh × 16 message passing steps, 40,000 steps, validation; `demo_5000.toml` is a
5000-step demo on 8 nodes) validated by pydantic models in `training/config.py` (`TrainingConfig` with sections
task, model (the model's own settings, e.g. `leviathan.config.LeviathanConfig`, selected by `architecture`), graph
(the graph store), mask (only `fill_value`), dataset, grain_dataset, normalization, policy, optimizer, checkpoints, …). Paths in the
TOML are relative to the data directory (`scripts/train.sh` passes `--data-dir /data`, where it binds the inputs). Grain worker/buffer settings come from `MOBYDICK_GRAIN_*` environment
variables (`data.grain_runtime.GrainRuntimeConfig`), not the TOML; Grain iterator checkpoints depend on the worker
count.
Variables (ARCO-OCEAN v2, 17 Dec 2026): targets `zos`, `thetao`, `so`, `uo`, `vo`, which are also inputs; static
inputs `deptho`, `seafrac`, `z`, `lsm` (no time dimension, as `land_sea_mask` in GraphCast); forcings 8 ERA5 variables
(`10u`, `10v`, `2d`, `2t`, `mslp`, `ssrd`, `strd`, and `tp` as `tp` and `tp_wet`) and the top-of-atmosphere incident
solar radiation `toa_incident_solar_radiation`; year progress in both. Until then (v1, 29 Oct 2026) the targets included sea ice (`siconc`,
`sithick`, `usi`, `vsi`), the static inputs `glorys_deptho`, `glorys_mask`, `glofas_mask`, `uparea`, and the forcings
`msl`, `tp` and river discharge `dis24`. Leviathan sizes its output from the targets (one channel per level of a
variable with depth, one for a variable without; `features.stacked_channels`), so any targets work (before, from
hard-coded lists of v1 names). Level weights sum to 1 (upstream GraphCast: mean 1),
so a volume variable's loss is about 1/n_levels of a surface variable's: surface variables have
`per_variable_weights` 0.0204 = 1/49 to count as one volume variable each (change them with the number of levels;
0.02 = 1/50 in v1).
`model.level_weights_coord` (default `depth`) and `model.level_weights_decreasing` (default true) set the level
weights: linear in that coordinate, summing to 1; `level_weights_coord = "thickness"` (since 17 Dec 2026, an option)
weighs levels in proportion to the layer thickness from the store's `depth_bnds` (49 levels at 1°: 1.0 m at the
surface to 448 m at the bottom, weights 1.9e-4 to 0.081; `level_weights_decreasing` does not apply).
**Weights within a level: sea area** (17 Dec 2026, PR "cell-geometry-weights"; maintainer's answer: the default, no
setting): every point of the loss and of the validation scores weighs `areacello × seafrac` of its level (the cell's
sea area; a partly sea cell by its share, land 0), replacing GraphCast's `cos(lat)` over the mask
(`losses.normalized_latitude_weights`, removed). `training.loss_masks.get_sea_area` reads them from the standardized
store at all its levels (surface weights at the first level for the variables without levels, volume weights at the
task's levels, scaled to a mean of 1 over the sea surface, with `thickness` as a coordinate); training passes them,
with the loss masks, through `Mask` to the loss (`area`); without them (tests) points count equally. The volume array
is one (levels, lat, lon) float32 for all volume variables (about 0.2 GB per GPU at 0.25° and 49 levels). At 1° the
sea surface is 3.62e14 m² (45,328 cells, 37.5 % of them partly sea); against `cos(lat)` the weight of a cell changes
by its sea share (median ratio 1.05, 1st percentile 0.005 for nearly-land coastal cells).
`training.validation` (`spatial_average`, `get_rmse`, `get_acc`, …) takes the same areas as an argument.

**Training loop** (`training/loop.py`, `loop.run`; the command in `training/commands.py`; helpers in `training/`:
`predictor`, `optimizer`, `checkpoints`, `saved_model`, `parallel`, `tensorboard`, `memory`, `loss_masks`): reads the
graphs (`get_graphs` →
`graph_store.read_graph_store`, `[graph] path`; the training store must have the file's grid), the predictor, an optax optimizer from named transformations, Orbax checkpoints,
TensorBoard logging, and a data-parallel map over the device mesh (`training.parallel.data_parallel`). The train step is
lowered and compiled once; its XLA memory analysis (`training.memory.run_analysis_and_report`, "Memory usage" in the
log) predicts GPU OOM before training starts.
- **Step order** (sequential on purpose; overlapping the next batch with the step gained only 2.5 %): batch to the
  GPUs, step, wait, validation if due, preemption check, checkpoint if due, TensorBoard, the step line `Step N
  timings: data D s, compute C s, checkpoint K s, total T s, elapsed E s` (parsed by JUBE). Metrics become host
  values only when saved or logged, and TensorBoard writes on process 0 only.
- **Checkpoints** (`[checkpoints]`, `training/checkpoints.py`): the loop decides the saves, after step n when `(n + 1) %
  save_interval_steps == 0` (a multiple of `validation.interval_steps`, so every regular checkpoint has a
  `valid_loss`), after the last step, and at a preemption. A checkpoint holds the state after its step, so
  `--continue` resumes at latest + 1 (before Nov 2026 it resumed at latest, one step behind). Retention:
  `LatestN(keep_latest)` for resuming (1 is enough: Orbax deletes older checkpoints only after the new one is
  committed, and an interrupted save leaves no committed step), plus `BestN(keep_best)` by validation loss; the
  final model is the best checkpoint, or the latest without validation. Orbax 0.12.4 with `best_fn` kept only the
  `max_to_keep` lowest single-batch losses, so it could delete the latest checkpoint (fixed Nov 2026). Checkpoint
  directories written before then store the metrics as a `(loss, diagnostics)` list and cannot be continued.
- **Preemption:** Slurm sends SIGTERM 120 s before the limit (`train.slurm`, `--signal=TERM@120`; KillWait is 30 s).
  JAX's preemption service catches it, all processes agree on a sync step (`reached_preemption`), the loop saves,
  waits for the commit and exits with status 75 without saving the model: resume with `--continue` (same
  `MOBYDICK_GRAIN_NUM_WORKERS`). Grain workers ignore SIGTERM (`data.pipeline.ignore_sigterm`), and the loop closes
  the iterator in a `finally` to stop them (Python's exit would send them SIGTERM and wait forever).
- **Orbax:** the per-process mesh workaround for Orbax issue 2545 was removed (fixed in the image's Orbax 0.12.4).
  A save copies one replica of each replicated array to the host (split over the GPUs by replica-parallel saving),
  inside the blocking part (0.4–0.6 s at 120 km × 8); the write runs in the background.
- **Measurements (4 Nov 2026, `training2647`):**
  - **Preemption at 50 km × 16 on 8 nodes** (jobs 2684368/2684369): all 32 processes reached the sync step within the
    second after SIGTERM. The save blocked 0.76 s, 1.3–1.6 s with the commit; the checkpoint is 392 MB (120 km × 8:
    222 MB, 0.42 s, 0.7 s). The continued run resumed at the next step.
  - **Host time per step** (1 node, 120 km × 8, new loop vs old, same node): equal within run-to-run noise; compute
    alternates between 0.40 and 0.42 s per step between runs. TensorBoard costs 7–8 ms per step on process 0: about
    260 µs per `tf.summary.scalar` call (eager TensorFlow dispatch; the writes themselves are queued), not the
    conversions. That is 0.6 % of a 50 km × 16 step, so it was left as is.
  - **Host-to-device copy of a batch:** about 19 ms at 50 levels, partly overlapped with compute already (waiting for
    it raises data time by 19 ms and lowers compute by 12 ms, at 120 km × 8 and 50 km × 16). Moving it into the
    dataloader could save at most 20–30 ms per step: not worth the code (bar for speed-ups: 150 ms per step).
  - **Non-determinism:** two identical runs give different parameters (median ‖a−b‖/‖a‖ per array 2.6e-4 after 60
    steps on 2 nodes). The losses hide it: each GPU's loss is a bfloat16 value (`Bfloat16Cast`), so most steps agree
    bit for bit and the others differ by one bfloat16 unit of one GPU (2^-12 of the 4-GPU mean). The source is XLA's
    non-deterministic GPU operations (atomic scatter-adds and reductions): with `--xla_gpu_deterministic_ops=true`,
    repeated runs and a restored run equal the uninterrupted run bit for bit (parameters and optimizer state), but a
    step takes 8.2 s instead of 0.42 s at 120 km × 8, and 50 km × 16 needs 81.5 GiB (OOM). Use it only to debug or
    to check restores (`APPTAINERENV_XLA_FLAGS`).

**Predictor stack** (`training.predictor.get_predictor`), outermost first:
`Mask` (`predictors/mask.py`, per-variable loss masks, sea-area weights) → `OutputNormalization` (`predictors/normalization.py`, residuals
/ the daily change of each level) → `InputNormalization` (minus the mean, over the std of each level; 0 outside the sea) →
`Bfloat16Cast` (`predictors/casting.py`, `[policy] bfloat16`)
→ the model of `[model] architecture` (`models.MODELS`; `Leviathan`, `leviathan/model.py`). Training is one-step;
`predictors/autoregressive.py` / `predictors/rollout.py` handle multi-step.

**Leviathan model** (`leviathan/model.py`, settings `leviathan/config.py`): runs on the graphs of a graph store
(`_graphs: model_graphs.ModelGraphs`, one mesh; a hierarchy is refused) and builds no connectivity (since 14 Dec 2026;
before, it built its encoder and decoder from the mesh, the mask and `radius_query_fraction_edge_length` /
`connected_grid_nodes`, settings now gone; see "Graph stores"). Grid nodes are the unmasked points (what
`connected_grid_nodes = true` gave): inputs are gathered there and predictions scattered back, zero elsewhere. The
model ignores the decoder weights (for the planned interpolating decoder). Saved models
(`training/saved_model.py`, since 17 Dec 2026; before, an `.npz` of GraphCast's serialized `CheckPoint` dataclass,
which cannot be loaded any more; in PR #25, of the same day, Orbax directories) are Zarr v3 directories written with zarr-python (no Orbax): the parameters (group `params`, the parameter
`name` of Haiku module `path` as the array `params/<path>/<name>`, one chunk, Blosc-zstd with shuffle) and
`SavedModelSettings` as JSON in the root group's attributes (`settings`: the frozen `[model]` settings, the task with
its levels resolved to depth positions, description, license); process 0 writes host copies into a temporary sibling
directory renamed when complete, and `--overwrite` replaces only a saved model. No mesh, grid or scales:
running one needs its graph store and scales (decided).
`load_model` restores the parameters as host numpy arrays whatever devices trained them. The model's settings are the
pydantic `LeviathanConfig` (frozen), the task one frozen pydantic `mobydick.task.Task` (the `[task]` table; `levels`
may be a selection, "all" or a slice, and `Task.resolve(positions)` gives the task at the dataset's levels, which
models need); the dataclasses `ModelConfig` and `TaskConfig` are gone. Three
`DeepTypedGraphNet`s (`gnn/deep_typed_graph_net.py`,
built from `gnn/typed_graph_net.py` blocks on `typed_graph.TypedGraph`) form encoder (grid2mesh), processor
(mesh_gnn, `gnn_msg_steps` steps) and decoder (mesh2grid). Feature construction is in `leviathan/features.py`;
geodesic edge features use `geometry/gis.py`.

**Memory controls** (`[policy]`):
- Every block is `hk.remat`'d with `save_and_offload_only_these_names`; the names are `embedder`,
  `graph_embedder`, `message_passing`, `graph_output`.
- These names mark block outputs, so offloading them to pinned host memory takes effect only with
  `remat_loss = true`, which checkpoints the whole loss.
- `scan = true` runs the processor with `lax.scan` over parameters stacked from `hk.lift`'d per-step params. It
  shares the parameter tree with the unrolled version (checkpoints are interchangeable), costs a few percent of
  compute and saves a lot of GPU memory.
- Avoid `lax.switch` inside the scan: host offloading there hits an XLA bug ("Expected instruction to have
  shape equal to…").
- `edge_chunk_size > 0` updates large edge sets in remat'd chunks (`typed_graph_net._edge_update`). It saves GPU
  memory but costs compute.

**Data** (`data/`: `source.py`, `stores.py`, `pipeline.py`, `grain_runtime.py`, `windows.py`;
`xarray_utils/xarray_jax.py`): windows of
the standardized anomaly store (zarr or SquashFS, read with xarray-tensorstore) fed through Grain multiprocessing
workers; inputs and residuals are normalized with the scales, and the boolean surface mask (from `moby-dick compute-mask`) comes
from the graph store. With the previous dataloader (zarr-python, standardizing per sample), host memory limited Grain to
about 2 workers at all 50 depth levels. With the new one (29 Oct 2026) every setting from 0 x 4 to 4 x 2 keeps the
GPUs busy at 50 levels and 8 x 2 runs out of host memory; the `.env` default is 1 worker x 2 threads.

**Meshes**: `meshing/` (seamsh, coastline shapefiles; the `mesh` extra: `ocean_mesh.py`, `size_fields.py`,
`coastline.py`, the command in `commands.py`) generates mesh files from `configs/mesh/*.toml`;
generated meshes and geometry live in `data/geometry` (gitignored, bound as `/data/geometry`; `geometry/` in the data
  directory of the configs).
- **Graph stores** (17 Dec 2026, `mobydick/graphs/graph_store.py`, written by `make-ocean-mesh` and
  `make-icosahedral-mesh`; the graph files of 14–17 Dec 2026 were NetCDF-4 with the same groups and variables, and
  the text below still says "graph file" for them; decided on 17 Dec 2026: one cloud-optimized format for data,
  graphs and models, Zarr v3 directories with consolidated metadata, every array one chunk compressed with Blosc
  (zstd, shuffle), written and read with `xr.DataTree`; `uniform_200km` gives a store identical to the NetCDF file,
  14 MB in 33 files, read 3–4× faster; `--overwrite` replaces only a graph store (`check_output`), as writing deletes
  the directory; NetCDF graph files are not read: regenerate them, or convert one with
  `xr.open_datatree(nc).to_zarr(...)`;
  decided on 14 Dec 2026: the simplest structure, groups read and written with `xr.DataTree`, no UGRID conventions; the UGRID mesh files
  of 27 Nov–14 Dec opened in QGIS and ParaView only with workarounds, dropped as fruitless): everything a model's
  graphs need, built once by `mobydick.graphs.model_graphs.build` (`ModelGraphs`: grid, meshes, `encoders[l]` level l−1
  → mesh
  l, `decoders[l]` mesh l → level l−1, the grid being level −1):
  - root attributes `levels`, `radius_query_fraction_edge_length` and `decoder_circumradius_factor`; `/grid`: `lat`, `lon`, boolean `mask` (the
    unmasked points, row-major, are the grid nodes);
  - `/mesh<l>`, finest first: `vertices` (Earth-centred metres), `faces`, `edges` (the processor's, directed, sender
    first), `mesh_size`, `size_<field>`, attributes `description` and `license`;
  - `/grid_to_mesh0`, `/mesh<l-1>_to_mesh<l>`: encoders (`senders`, `receivers`), radius query from the lower level's
    nodes, radius `radius_query_fraction_edge_length` × the longest triangle edge at each vertex;
  - `/mesh0_to_grid`, `/mesh<l>_to_mesh<l-1>`: decoders, the 3 vertices of each receiver's closest face, with the
    barycentric `weights` of the closest point (float32; `geometry.basis.barycentric_coordinates`, one trimesh query),
    the weights of the planned interpolating decoder. Links are one-way: no coarse-in-fine links, no distance or
    `inside` flag (unused). **Decoder cutoff** (15 Dec 2026, same rule for every decoder): a receiver whose orthogonal
    projection onto its closest face's plane is more than `decoder_circumradius_factor` circumradii (1.5 in every
    shipped config, ≥ 1 so that a node inside a face is never dropped) from the face's circumcentre gets no edges
    (`geometry.basis.circumcircle_distances`): a node in a basin or channel the mesh leaves out is no longer decoded
    from a face hundreds of km away. Kept nodes keep the clamped weights of the closest point. Such a grid node gets
    only Leviathan's update of its own latent (the mesh2grid GNN updates every grid node), so since 16 Dec 2026 it is
    left out of the loss and predicted as its input (`ModelGraphs.decoded_grid_mask`, combined into
    `training.loss_masks.get_loss_masks`; training logs how many); in the V-cycle the finer mesh keeps its own state
    there. **Ties** (16 Dec 2026): when the closest point is a vertex or lies on an edge, every face containing it is
    as close, and the closest-face query returns any of them; the node is kept if any of them passes the cutoff, and
    decoded from the one with the shortest longest edge among those that do (`model_graphs.break_ties`, weights below
    1e-6 taken as 0), with the weights of the same closest point: Leviathan's decoder edges come from all 3 vertices
    whatever their weights, so the largest face (the easiest to pass) would add long edges. Against the query's face:
    `uniform_50km` 15 more grid nodes kept (none lost) and another face for 82 kept nodes, `uniform_25km` 9 and 69,
    `hierarchy_50km_coast_10km` 11 and 55 (its mesh-to-mesh decoder: the same nodes, another face for 504); the
    longest decoder edge is unchanged (62.1 km at 50 km). At 50 km 13,872 grid nodes have such a closest point; the
    step takes 0.2 s (the query 13 s).
    Graph files made before then differ in these nodes.
  The mask, the radius and the cutoff are the `[graph]` table of every mesh config (`graphs.config.GraphConfig`); the
  mesh commands read the mask before meshing. Encoder and decoder edges equal, in the same order, those Leviathan and graph-statistics
  built themselves before (a test; and on 14 Dec 2026 on the laptop for `uniform_120km` and every level of
  `hierarchy_50_120_300km`, with a local GLORYS surface mask of 693,310 ocean points, which is ARCO-OCEAN version 2's
  mask, see below; the training mask has 693,039). `make-ocean-mesh` with the graphs (laptop): 120 km 31 s and 3.1 GB
  peak (0.9 GB without them), 11.5 MB file; the hierarchy 49 s, 3.7 GB, 30.6 MB. gzip 4 with shuffle on every array.
  - **Cutoff at 1.5 on `hierarchy_50_120_300km`** (its version of 27 Nov 2026, now `hierarchy_50km`; 15 Dec 2026,
    laptop, local mask of 693,310 points): left out 1,213 grid nodes (0.17 %), 6,343 mesh0 nodes (3.5 %) and 1,790 mesh1
    nodes (5.8 %); the longest decoder edge goes from 196 to 75 km (to the grid), 1,546 to 186 km (mesh1 → mesh0) and
    2,007 to 480 km (mesh2 → mesh1). The test costs 0.1 s per decoder against 11 s for the closest-face query. The
    long edges were shortcuts: with them the hierarchy × [16, 16, 16] linked the Black Sea to the Aegean and the Gulf
    of Boothia to Foxe Basin in 0–4 steps;
    without them 20–29 and 62 steps (the uniform meshes' values), and Baltic–North Sea ocean → basin falls from 99.8 %
    to 49.5 %. Graph files written before then lack the attribute: regenerate them. With the default
    `mesh2grid_edge_normalization_factor` (none) Leviathan divides decoder edge lengths by the longest decoder edge,
    which the cutoff shortens: a model trained on a graph file from before the cutoff gets other edge features on a
    file from after (do not mix them). `ModelGraphs` checks that each decoder gives every node 0 or 3 edges and
    reaches some node.
  - **Masks of the graph files** (16 Dec 2026): every graph file made on the laptop used `data/glorys_mask_surface`
    (693,310 sea points), which equals cell by cell the surface sea mask of ARCO-OCEAN version 2, `seafrac > 0` at
    the first level (`s3://ogs-arco-ocean/historical/res=0p25`, Icechunk, read anonymously; same grid; copy in
    `data/arco_ocean_v2_mask_surface`, 43,889 of its cells partly sea). The training mask on JUPITER (`glorys_mask`
    of version 1 at level 0, `moby-dick download-mask`) has 693,039 points: graph files made with it differ.
  - **Grid points with no mesh input** (16 Dec 2026, the meshes of 16 Dec, the version 2 mask): points with neither
    encoder nor decoder edges (their prediction comes only from their own input, through the decoder's update of their
    own state; left out of the loss since 16 Dec 2026, with every other undecoded point): `uniform_50km` 4,829 (0.70 %;
    5,210 without encoder edges, 5,845 without decoder edges), `uniform_25km` 5,241, `uniform_100km` 4,398,
    `uniform_200km` 4,002, `bathymetry_50km` 4,895, `hierarchy_20km_coast_20km` 5,334, `hierarchy_50km_coast_10km` 5,602
    (0.81 %), `lambrechts` 2,438 (with the Black Sea, Azov and Marmara, up to 1,180 km from the mesh); the 27 Nov
    hierarchy had 673. Half of them lie north of 60° N (2,391 at 50 km) and 902 are single coastal points; at 50 km they
    lie a median 23 km (90th percentile 78 km, at most 276 km) from the nearest vertex. Largest clusters at 50 km (≥ 50
    points): Khatanga Gulf, Franz Josef Land, the north of the Gulf of California, the Alexander Archipelago, the fjords
    of Ellesmere Island, Svalbard, northern and eastern Greenland (Uummannaq, Scoresby Sund) and Baffin Island, the
    Strait of Magellan, the Strait of Georgia, the Seto Inland Sea and the Danish Belts. The count follows the mesh size
    at the coast more than the coastline: both the encoder radius and the cutoff shrink with the coastal triangles
    (`hierarchy_50km_coast_10km`, 10 km at the coast: points a median 12 km from the mesh; the 27 Nov hierarchy had 50
    km triangles at its 10 km coastline). Script:
    `scratch/claude-work/ee403142-74a9-4412-a651-a4d81d21e8b1/mask_v2/orphans.py` (laptop).
- **Settings:** validated by `meshing.config.MeshGenerationConfig` (pydantic, unknown keys rejected). It holds the gmsh
  options, smoothness, domain shapefile, boundary coarsening, and a list of size fields discriminated by `name`
  (`uniform`, `shore_proximity`, `bathymetry`, `bathymetry_hessian`), each type at most once. The target size is the
  minimum of the fields. Invalid settings and an existing output fail before meshing.
- **Tests:** `tests/test_meshing_config.py` validates the shipped configs (and that uniform ones name their size) and
  meshes a synthetic coastline (a ring at 70°S, 1000 km, 0.5 s).
- **Reproducibility:** regenerating `uniform_120km` with the current code gives identical vertices and triangles.
- **Fixed on 30 Oct 2026:**
  - `write_ocean_mesh` wrote the whole mesh with every view (`PostProcessing.SaveMesh = 1`); now only with the first.
    Files written before then hold the mesh once per view (twice for the uniform meshes): they still read correctly.
  - `read_mesh_data` swapped description and license, so models saved before then carry them swapped.
  - `read_mesh` reused the views of meshes read before (`gmsh.open` keeps them), so reading a second mesh in the same
    process failed with a `KeyError`; it calls `gmsh.clear()` first.
- **Naming:** uniform meshes are named by their target size in km (`uniform_120km` was `uniform_coarse` until 30 Oct
  2026; the `uniform_coarse.msh` and `uniform_fine.msh` symlinks to the new names were removed on 8 Nov 2026). Each
  mesh file stores the size fields it was made with (`mesh_size` and `size_<field>`; the old `.msh` files: views
  `MeshSize` and one per field) and the config's description. Measured median edge lengths match the targets: 117.8 km for 120 km, 34.9 for 35, 30.0
  for 30.
- **The 25 km mesh** (`uniform_25km`, formerly `uniform_fine`, 704,078 nodes, 31 Jan 2026):
  - its stored size field is 25 km at every node, and its median edge is 25.0 km;
  - it was made from a config that was never committed: `uniform_fine.toml` asked for 30 km then, and for 35 km later,
    identical to `uniform_35km.toml` (its `domain.sampling` is ignored by the code). It was replaced on 30 Oct 2026 by
    `uniform_25km.toml`;
  - node counts scale as 1/size², so 363,900 × (35/25)² ≈ 713,000;
  - its description (150 km), and that of the 120 km mesh, came from an outdated template; both `.msh` files keep it.
- **Seeds and optimisation** (27 Nov 2026, seamsh 0.6.0+fork): `[coarsen_boundaries] x0` is one point or a list of
  seeds (`x0_projection = "equirectangular"` for (latitude, longitude) in degrees, the order of the `point_refinement`
  points, swapped for seamsh by `CoarsenBoundariesConfig.seeds()`; default the North Pole in stereographic metres);
  the water reachable from any seed is kept, so a seeded enclosed sea whose straits close is a separate piece of the
  mesh. seamsh logs a warning for a seed whose basin the coarsening loses; a seed on land meshes that land without a
  warning, so `make-ocean-mesh` logs every piece (up to 20, largest first, with positions) at INFO. `[mesh] optimize`
  (default true) runs gmsh's Relocate2D after meshing. After meshing, `make-ocean-mesh` logs a warning for each
  component of at most `[mesh] small_component_max_faces` (3; 0: no check) triangles (a sea smaller than the mesh
  size is one triangle). seamsh's progress bars show only on a terminal. Tests on the synthetic channel coastline:
  `tests/test_meshing_config.py`.
- **Hierarchies in one config** (27 Nov 2026): `MeshGenerationConfig` takes one mesh (`coarsen_boundaries`, `fields`)
  or `[[levels]]`, finest first, each with its own `coarsen_boundaries` (seeds included) and `fields`;
  `make-ocean-mesh` loads the coastline once, meshes each level in a gmsh model of its own, refuses levels not finest
  first (by vertex count, since 15 Dec 2026; the median edge until then, which a 10 km shore-proximity field at every
  level makes about equal) and writes one graph store with the encoders and decoders between levels (`--msh F.msh` gives
  `F_<name>.msh` after each level's `name`, `F_level<l>.msh` for a level without one; names are unique). With
  `--msh`, the gmsh files are written only after the level-order check passes. They hold the triangles and nodes of
  the graph store, one discrete surface per piece, largest first, so that gmsh colours the pieces apart (since 15 Dec
  2026; before, the whole gmsh model, whose geometry points, such as the coastline's B-spline control points, lie off
  the mesh and showed in gmsh).
  **15–16 Dec 2026** (maintainer's revision; replaced by the configs of 16 Dec 2026, below) four hierarchy configs,
  named after the finest level, each level's
  mesh size growing linearly from the coastline's coarsening size to the level's size (`shore_proximity`, `field_max`
  the width of six geometrically growing rows, `n_max = 5`; with `n_max = 4` the 50 km hierarchy had 3.5–5 % fewer
  vertices), seeds at each level for the seas lost without one that stay pieces of at least 15 triangles. Made locally:
  - `hierarchy_50km.toml` (was `hierarchy_50_120_300km.toml`): levels 50 / 120 / 300 km, coastline at about half the
    size (25 / 60 / 160 km; the Strait of Gibraltar closes at 25 km, the Strait of Sicily at 160 km), `field_max` 220 /
    525 / 1,345 km, 7 / 13 / 13 seeds besides the North Pole; 235,505 / 52,441 / 11,014 vertices (27 Nov: 181,970 /
    30,916 / 5,001), 8 / 13 / 14 pieces; 5,865 grid points undecoded (12,921 without seeds: Arctic fjords and
    channels), 3,334 and 1,707 nodes left out by the mesh-to-mesh decoders (Aegean islands, Canadian Arctic,
    Philippine and Molucca seas, Bahamas); 51 s, 3.7 GB, 39 MB.
  - `hierarchy_20km.toml`: levels 20 / 80 / 320 km, coastline 10 / 40 / 160 km, `field_max` 85 / 350 / 1,395 km, 3 / 7
    / 13 seeds; 1,249,314 / 103,791 / 10,641 vertices, 4 / 8 / 14 pieces; 7,029 grid points undecoded, 14,947 and 3,993
    nodes left out (Canadian Arctic, gulfs of the Kara Sea, Philippine seas, Aegean islands, fjords of Antarctica,
    Greenland and Chile); 3.4 min, 5.6 GB, 140 MB.
  - `hierarchy_50km_coast10.toml` and `hierarchy_20km_coast10.toml`: the same levels, the coastline at 10 km at every
    level, `field_max` 155 / 290 / 600 km and 85 / 215 / 630 km, seeds in the Black Sea, Azov and Marmara only (941 grid
    points lost without them at 50 km); 374,815 / 230,389 / 205,822 and 1,249,314 / 265,183 / 204,745 vertices, 4
    pieces per level; 6,718 and 7,029 grid points undecoded, 6–10 nodes left out by each mesh-to-mesh decoder; the
    10 km coast dominates the coarser levels (median edge about 25 km at every level of the 50 km one, hence the
    vertex-count order check); 2.4 and 4.4 min, 4.1 and 4.9 GB, 85 and 172 MB.
  The description below is of the version of 27 Nov 2026 (then `hierarchy_50_120_300km.toml`).
  (decided: the finest keeps the strait refinement and one connected ocean;
  the coarser levels coarsen the coastline at their size, with seeds, and may be in pieces), made locally on 27 Nov
  2026 (seamsh 0.6.0+fork, gmsh 4.15.2 macOS wheel, 41 s, 1.4 GB, 26 MB file):
  - 50 km: 181,970 nodes, one piece; targets failed at the coast (worst gamma 0.01, smallest angle 3.7°, 0.39 % below
    0.8; 79 % of the poor faces touch the coast): the 10 km coastline and the 3 km strait elements.
  - 120 km: 30,916 nodes, 8 pieces (ocean, Mediterranean 218 triangles, Hudson Bay 119, Red Sea 70, Black Sea 66,
    Baltic 25, Persian Gulf 25, Azov 5); targets met (worst gamma 0.42, smallest angle 21.3°, 0.19 % below 0.8). The
    White Sea is lost; the Gulf of California stays in the ocean.
  - 300 km: 5,001 nodes, 3 pieces (ocean, Mediterranean, Hudson Bay); targets met (0.68, 33.7°, 0.46 %). Lost: Black
    Sea, Azov, Baltic, Red Sea, Persian Gulf, Gulf of California, White Sea (not seeded: lost seeds only warn).
  - Nodes outside the next coarser mesh: 7.3 % of the 50 km nodes (coasts, lost seas), 10.4 % of the 120 km ones.
  - The 120 km mesh of `uniform_120km.toml` (10 km coastline) fails the targets: worst gamma 0.04, 1.24 % below 0.8,
    smallest angle 7.3°, 87 % of the poor faces at the coast.
  - All seeds checked at sea against the GLORYS static depth (`data/dataset/glorys12_static_res-0p25_levels-10.zip`).
    seamsh's lost-seed warnings print the seed as (longitude, latitude), the order it receives.
- **Mesh configs since 16 Dec 2026** (maintainer's revision; seamsh 0.6.0+fork, made on the laptop): one coastline
  coarsening per config, the same at every level, no strait refinement, seeds for the seas behind closed straits. Every
  level coarser than its coastline has a `shore_proximity` field from the coastline's size to the level's size over
  `field_max` = (√3/2)(size_max − size_min) / ((size_max/size_min)^(1/n) − 1) with n = 6: the width of n rows of
  triangles, a triangle's height apart, whose sizes grow geometrically (the derivation is in each config; the
  maintainer's draft had √(3/2) for the row spacing). `tests/test_meshing_config.py` checks these conventions.
  - **Code changes with them:** `shore_proximity` measures the distance from the level's coarsened coastline (before,
    it read the shapefile again, so islands, seas and fjords the coarsening removes still refined the mesh for up to
    `field_max` around them: uniform 200 km 90,630 vertices then, 76,670 now); its `filepath`, `physical_name_field`
    and `curve_type` settings are gone. `bathymetry_hessian` fills land with the nearest sea depth before smoothing
    (before, with 0: a step at every coast).
  - `uniform_<N>km` (25 to 200 km): 20 km coastline, `shore_proximity` 20 → N km, seeds in the Mediterranean, Black Sea,
    Azov, Marmara and Baltic (the Red Sea needs none: Bab-el-Mandeb stays open at 20 km). Gibraltar, the Danish and the
    Turkish straits close: the Mediterranean, Baltic, Black Sea, Azov and Marmara are separate pieces, so no message
    passes between them and the ocean (the meshes before 16 Dec linked them within 0–6 steps). Lost without a seed: the
    north of the Gulf of California (92 grid points at 50 km), Arctic channels and fjords (Svalbard, Franz Josef Land,
    Severnaya Zemlya, the Canadian Arctic, Greenland), the Strait of Magellan, the Strait of Georgia. Vertices at 25 /
    30 / 35 / 40 / 50 / 60 / 70 / 85 / 100 / 120 / 150 / 200 km: 723,183 / 525,894 / 406,546 / 327,437 / 234,287 /
    182,578 / 151,084 / 122,182 / 106,627 / 94,640 / 84,416 / 76,670 (the 20 km coast dominates the coarse meshes: about
    10,000 vertices would cover the ocean at 200 km); 6 pieces each; 5,100–6,200 grid points too far from the mesh to be
    decoded. The 50 km mesh meets every quality target (worst gamma 0.57, smallest angle 26.8°, 0.25 % below 0.8), which
    the 10 km coastline failed. `uniform_mini.toml` was removed.
  - **Not the meshes of before** (decided: accepted, documented): graph files made from the uniform configs before
    16 Dec 2026 (10 km coastline, strait refinement) are different meshes under the same names: do not mix them in
    comparisons. `uniform_50km`, the production mesh, has 234,287 vertices (181,970 before, +29 %): check the GPU
    memory (memfit) before production runs. The coarse meshes are no longer a resolution series (85–200 km: 77–122 k
    vertices), so the JUBE baseline (`uniform_120km`, about 3× its old size), `demo_5000` and the mesh studies are
    not comparable with earlier results.
  - `bathymetry_<N>km` (25, 50, 100, 200 km): as `uniform_<N>km` with a `bathymetry` field (GLORYS12 `deptho`, linear
    in √depth from 20 km at zero depth, `q_low = 0`, to S at its 90th percentile, ~5,300 m) instead of the uniform
    one, and `shore_proximity` 20 km → S; S = 26 / 60 / 151 / 350 km matches the uniform vertex counts (730,212 /
    238,048 / 107,919 / 77,256, within 1.6 %; estimated first from ∫ dA / s² on the depth grid, then meshed). With
    20 km on the shallowest tenth of the ocean (`q_low = 0.1`, ~231 m), the 100 and 200 km meshes would exceed the
    uniform counts at any S. At 25 km the field barely varies (20–26 km). Quality at 50 km: worst gamma 0.59, smallest
    angle 27.1°. They replace `lambrechts_mini` and `lambrechts_coarse` (removed) for comparisons with the uniform
    meshes.
  - `lambrechts.toml`: the World Ocean mesh of Lambrechts et al. (2008, section 3.3): shore proximity 30 → 200 km over
    500 km, √depth 25–500 km and the bathymetry Hessian 25–500 km (both between the 10th and 90th percentiles, which
    the paper does not give), 10 km coastline, no seeds besides the ocean (Black Sea, Azov, Marmara lost). 393,980
    triangles (the paper: 436,409, GSHHS and ETOPO1), 205,118 vertices; worst gamma 0.34, smallest angle 13.8°
    (below the targets), 0.84 % below gamma 0.8, most poor faces away from the coast (the Hessian's sharp size changes
    over seamounts and trenches). Without the Hessian field: 109,534 vertices, 0.32, 10.1°, 1.05 %.
  - Hierarchies, `hierarchy_<N>km_coast_<C>km`, levels finest first, the same seeds at every level (20 km coastline:
    as the uniform configs; 10 km: Black Sea, Azov, Marmara): `hierarchy_20km_coast_20km` (20 / 80 / 320 km; the
    20 km level has no `shore_proximity` field) 1,085,899 / 130,025 / 69,005 vertices, 6,219 grid points undecoded;
    `hierarchy_20km_coast_10km` 1,211,259 / 223,398 / 151,616, 6,920; `hierarchy_50km_coast_20km` (50 / 200 km, the
    meshes of `uniform_50km` and `uniform_200km`) 234,287 / 76,670, 5,845; `hierarchy_50km_coast_10km` 323,882 /
    164,264, 6,466. Mesh-to-mesh decoders leave out 4–13 nodes. Times 1–4.2 min, at most 3.8 GB.
- **Descriptions** of all `configs/mesh/*.toml` match their fields (checked on 30 Oct 2026). The `lambrechts*`
  configs took the smaller of a shore-proximity and a bathymetry field; they said "uniform 300 km" before.
- **Coastline version** (checked on 16 Dec 2026): `ne_10m_coastline` (Natural Earth 1:10m physical) has file version
  `5.0.0-pre9` (its `VERSION.txt`), the same file in every release from 5.0.0 to 5.1.2 (May 2022, the latest) and on
  `master` of `nvkelso/natural-earth-vector`; the CDN's zip (naciscdn.org) is that file. The laptop copy is identical
  (`git hash-object` of the `.shp`: `2066748e6cc68b7e6ac701d486658cb721cb772b`). The configs said "version 4.1.0"
  until 16 Dec 2026: the newest entry of the version history in the bundled README, which was not updated for 5.0
  (release 4.1.0 shipped file version 4.0.0, a different file). Graph and mesh files made before then carry the old
  text in their `description`. To do: check the JUPITER copy in `data/geometry/ne_10m_coastline` the same way.
- **Encoder edges across land: parked** (16 Dec 2026, maintainer's decision after a feasibility study). Idea: drop an
  encoder edge when land (an isthmus, a peninsula, an island) lies between its ends, so that a node does not see
  across it. Prototype (scratch, `hierarchy_50km`, laptop): Natural Earth's `ne_10m_land` (version 5.1.1, the same
  file from release 5.0.0 to 5.1.2) in the south-polar stereographic plane, where the point at infinity is the North
  Pole (water): every land mass, Antarctica included, is a bounded polygon, and `shapely.union_all` dissolves the
  seams of land split at ±180° and Antarctica's slit to the pole (no stitching of coastline lines, which the
  north-polar plane needs: pieces, 100 m gaps at the antimeridian, Antarctica a ring around the land); an STRtree of
  the rings in pieces of 50 points finds the edges that touch land; each such edge is intersected with those land
  polygons, and a land part touching neither end is a crossing (an end on land is a coastal node, not a crossing:
  22 % of mesh0's boundary vertices lie on Natural Earth land, so no end may be assumed at sea). Edges are straight in
  the plane, not great circles: up to ~4.5 km off for 200 km edges at 70° S, ~0.8 km at the equator, under 0.2 km for
  grid → mesh0 edges; exact crossings would need gnomonic projections (six cube faces). Cost: 36 s and 1.5 GB for the
  three encoders. Edges dropped by the width of the land crossed (median 2.9 / 5.0 / 8.9 km for the three encoders):

  | Encoder (edges) | any land | ≥ 1 km | ≥ 5 km | ≥ 20 km |
  |---|---|---|---|---|
  | grid → mesh0 (1.02 M) | 2,348 (0.23 %) | 1,974 | 633 | 17 |
  | mesh0 → mesh1 (361 k) | 5,699 (1.58 %) | 5,167 | 2,845 | 301 (0.08 %) |
  | mesh1 → mesh2 (81 k) | 2,595 (3.20 %) | 2,450 | 1,780 | 646 (0.80 %) |

  With any land, 962 grid points and 637 mesh0 vertices (archipelagos: Bahamas, Cuba, Indonesia) lose all their
  grid → mesh0 edges, 1,888 mesh0 and 899 mesh1 nodes all their mesh-to-mesh edges; with ≥ 20 km, none, 33 and 142. A
  threshold on the land mass's area does not help (a 2 km cape of Eurasia is Eurasia). Most crossings are capes,
  islets and coastline wiggles of a few km; real barriers (≥ 20 km) are rare, so the feature was parked. If taken up:
  a minimum land width (~20 km), the encoders only, shapely in the `mesh` extra, and land and coastline from the same
  release (`ne_10m_land` has 2,741 small islands the coastline lacks). Earlier variants measured: grid-mask sampling
  (rule ocean…land…ocean, ~1 s per encoder) and the coastline lines with 3D arc intersections (4.3 s for grid → mesh0).
- **seamsh limits the domain** (11 Nov 2026, read from the fork's `develop` at `f1ab87d` and measured with the
  standalone `validate_seamsh.py`): `coarsen_boundaries` keeps only the water reachable from the single seed `x0`
  (moby-dick: the stereographic origin, the North Pole) by a flood fill over a Delaunay triangulation of the coastline
  samples that crosses only edges longer than the coarsening size, so basins behind narrower straits are dropped:
  Black Sea and Sea of Azov at 10 km (all configs), plus the Mediterranean and Baltic at 20 km, the Red Sea at 30 km,
  the White Sea at 50 km. `seamsh.gmsh.mesh` also builds one plane surface (largest loop exterior, all others holes),
  so a second basin could not be meshed anyway. Natural Earth's coastline counts ice shelves as ocean. Mesh files
  hold nodes in no triangle: the outlines of islands smaller than the mesh size, which survive the coarsening but are
  covered by triangles (743 of 34,750 nodes at 120 km, 632 islands up to ~100 km across; 655 of 181,980 at 50 km);
  `read_mesh` dropped them and logged how many (11–27 Nov 2026; the `.msh` reader is gone, and `make-ocean-mesh`
  writes the nodes of the triangles only). A
  refactoring of seamsh (tests, hooks, fixes, several seeds and one surface per basin) is prepared in a separate PR to
  the fork's `develop`: kit with PR guide, notes (bugs with line numbers), validation script, reference results, data
  and moby-dick's mesh code in `$PROJECT/claude-work/ed336b51-7c1c-4db2-b3ca-b6880ad836fd/seamsh-refactoring-kit{,.tar.gz}` (copy it out before this session's directory is deleted). The script reproduces
  `uniform_120km.msh` exactly (vertices within 1.4e-9 m, same triangles).
- **Black Sea in the configs (11 Nov–16 Dec 2026; seeds since then):** every ocean config refined the coarsening
  (`[[coarsen_boundaries.fields]]`, 250 m, growth 0.02) and the mesh (`[[fields]]`, 3 km, growth 0.3) with the
  `point_refinement` field at the Bosporus, Dardanelles and Kerch Strait.
- **Meshes made with seamsh v0.6.0+fork (12 Nov 2026):** `pyproject.toml` pins the fork's release tag (its
  `doc/fork.rst`: moby-dick's calls run unchanged; `mesh` optimises the triangles by default, so meshes differ; files
  hold no node outside the triangles; `x0` may be several seeds). The ten `data/geometry/uniform_*km.msh` are
  regenerated from the configs with it (copies in `$FSCRATCH/graphcast/data/geometry_seamsh060_2026-11-12`, with their
  graph statistics); the previous generations are in `data/geometry/previous_2026-11-12/` (seamsh `f1ab87d`, with the
  straits) and `data/geometry/previous_2026-10/` (without the Black Sea, mesh stored twice). Runs from before 12 Nov used
  the older meshes. Against seamsh `f1ab87d` with the same configs: one component each, the Black Sea and Sea of Azov
  in; triangles better on the whole (25th percentile of the smallest angle per face +1° at every size, median
  volume-length up), smallest angle better at 85, 70, 50, 30 and 25 km (25 km 5.4° → 9.0°), slightly worse at 100, 40
  and 35 km (100 km 3.7° → 3.4°); 2–3 % fewer encoder edges; ocean points without encoder edges within ±5 % (120 km
  287, 50 km 774, 25 km 2,157; none inside a triangle; 2–9 in the Black Sea box), longest decoder edge 261 km (120 km),
  196 km (50 km); no node dropped when reading. Path scaling over the ten meshes: L = 0.542 · N^0.501 (within 3.1 %),
  L × edge 11,300–12,200 km, diameter ≥ 2.65 · N^0.45. The strait elements carry no grid point but are the only link to
  the Black Sea, Azov and Marmara: without the nodes in neither encoder nor decoder, 4 % of the paths between
  data-carrying nodes break at 120 km (0.3 % at 50 km); the Black Sea is 45 (120 km) and 48 (50 km) hops from the
  Aegean. Mesh-to-mesh encoder 50 → 120 km: 6 finer vertices without edges, all outside the coarser mesh.
- **The Black Sea can be kept with today's seamsh** (11 Nov 2026, `strait_experiment.py` in the kit): the 1:10m
  coastline keeps the straits open (narrowest gaps: Bosporus 1.09 km, Dardanelles 2.36 km, Kerch 2.51 km). A
  coarsening size of 0.25–0.5 km at the three straits growing by at most 0.05 km per km to 10 km (they are 30–60 km
  long: faster growth closes them again), and a mesh size of 1–3 km there growing 0.3 km per km to the base size, give
  one connected ocean with the Black Sea and Sea of Azov: at 120 km 34,449 used nodes with 3 km (34,007 today),
  34,621 with 1 km; at 50 km +849 nodes with 1 km; smallest angles unchanged (7.2° at 120 km, 15.0° at 50 km),
  shortest edges 1.4 km / 0.9 km, meshing time unchanged (now in the configs: see the bullet above). For the processor
  the Black Sea stays a separate basin: 47–61 hops from the Aegean through the strait elements, more than any
  `gnn_msg_steps`; what changes is that its ocean points get mesh vertices. A coarser coastline (30 km) with nine
  straits refined keeps every basin but lowers the smallest angle at 120 km to 2.5°: 10 km stays the better choice.
- **Processor edges go both ways since 11 Nov 2026:** `graphs.mesh.faces_to_edges` (from GraphCast) gave each face's
  edges in one direction, which covers both only on a closed mesh. On the ocean meshes the coastline edges belong to
  one face, so they were one-way (3,612 of 194,040 edges at 120 km, 9,357 of 1,061,739 at 50 km): every model trained
  on ocean meshes before then, including the mesh study and the icosahedral comparison, passed messages along the
  coast in one direction only. Their reverses are now appended (`.msh` files unchanged: edges are rebuilt from the
  faces when read). Rerun with both fixes (two-way edges, encoder radius from the longest triangle edge; meshes without the Black Sea; study `edge_fixes`, jobs 2841380–2841383, 46 node-h): validation loss 120 km × 8 0.08382 → 0.08373 (−0.10 %), 50 km × 16 0.07524 → 0.07494 (−0.39 %), within the seed spread (0.04–0.40 %), every variable within ±1.1 %; XLA memory +1.1 GiB (120 km, 54.9 GiB) and +0.8 GiB (50 km, 74.8 GiB); step time +8 % / +3.5 %, within the run-to-run variation. No measurable effect on skill.
- **Coverage of the ocean points** (8 Nov 2026, `moby-dick graph-statistics`): the uniform meshes' domain leaves out the
  Black Sea, so about 900 ocean points of the training mask (40–47° N, 27–42° E) are decoded from the vertices of the
  nearest face in the Aegean, up to 1,232 km away, and are never encoder senders. In all, 2,222 (120 km) and 2,342
  (50 km) ocean points had no encoder edge; the others were coastal points farther from every vertex than the local
  radius (0.6 × target size): 1,129 (120 km), 820 (50 km), 616 (25 km) inside a triangle, the rest outside the mesh.
  The icosahedral mesh covers every point. Since 11 Nov 2026 the radius is 0.6 × the longest triangle edge at each
  vertex, which reaches every point inside a triangle (5–8 % more encoder edges): 1,222 (120 km), 1,725 (50 km) and
  3,099 (25 km) points remain without encoder edges, all outside the mesh domain: the Black Sea (936) and coastal
  channels and ice-shelf fronts (e.g. Tierra del Fuego, the Weddell Sea). A radius of 1.0 × the longest edge leaves
  993 / 1,191 / 1,546 for 2.9 × the encoder edges. Mesh hierarchies: finer vertices without encoder edges to the
  coarser mesh went from 260 to 2 (50 → 120 km) and 802 to 8 (25 → 50 km), the rest outside the coarser mesh.
  To fix the rest: the Black Sea and the coastal gaps in the domain, or out of the mask.
  - Mesh vertices without encoder edges are not lost: on the 25 km mesh 7.8 % of the vertices receive no grid point
    (radius ~15 km against a 0.25° grid, i.e. a mesh finer than the grid), but the processor updates every vertex at
    every step (`_run_mesh_gnn` has no node mask; their encoder state is the embedding of their position) and 99.3 %
    of the vertices send decoder edges. Such a vertex starts without data and holds its neighbours' after one step:
    it costs one step of reach there, not coverage.
  - Vertices in neither the encoder nor the decoder never exchange data with the grid but are full processor nodes:
    they receive and pass on messages at every step. Measured (11 Nov 2026, `relay_nodes.py` in the session
    directory, shortest paths between the other nodes from 32 sources, with and without them): on the icosahedral
    mesh they are the 9,591 land vertices (23 %), and they are needed as relays: without them 20 % of the paths
    between data-carrying nodes get longer (mean × 1.032), across continents. On the ocean meshes they are the 233
    (120 km) and 1,122 (50 km) vertices poleward of 60° S, median 79° S, i.e. under Antarctic ice shelves outside
    the GLORYS mask: dead ends, with no path between data-carrying nodes through them (one 120 km vertex is connected
    to the rest only through them; at 50 km 0.2 % of the paths get longer); they still exchange messages with their
    neighbours.

## Repository notes

<!-- REUSE-IgnoreStart -->
- Licensing follows the [REUSE specification](https://reuse.software/spec-3.3/) (since 7 Nov 2026); check it with
  `uvx reuse lint` (license texts in `LICENSES/`; `LICENSE` stays for GitHub).
  - Code, configs, scripts and docs are Apache-2.0. Images and animations are CC-BY-4.0. The Argonne, GRC and OGS logos
    in `assets/poster.svg` are their owners' trademarks.
  - Every file that takes comments starts (after a shebang) with `SPDX-FileCopyrightText: YEAR Stefano Campanella`
    (year the file was added) and `SPDX-License-Identifier: Apache-2.0`; Python files add the Apache license text.
  - Files without such a header (Markdown, HTML, CSV, notebooks, images, lock files, the container template) are
    covered by `REUSE.toml`: add a pattern there for new kinds of files.
  - Files with code from GraphCast also keep `SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited` and a
    sentence saying they were modified (Apache §4(b)), and are listed in `NOTICE` (§4(d)): update it when code from
    GraphCast is copied into another file. `spack/templates/container/moby-dick.def` is Spack's Singularity template
    (Apache-2.0 OR MIT), modified.
  - The license grants no rights to DeepMind's, Google's or GraphCast's names (§6), hence the rename to Moby-Dick.
  - **Dependencies** (audit of 12 Nov 2026, the image's 224 Python distributions and the Spack libraries; tables in
    `$PROJECT/claude-work/ed336b51-7c1c-4db2-b3ca-b6880ad836fd/licenses/`; not legal advice):
    - All direct dependencies are permissive (Apache-2.0, BSD, MIT, PSF-like; tqdm MPL-2.0 AND MIT, file-level
      copyleft, fine unmodified) **except gmsh** (GPL-2.0-or-later with the Gmsh exception, Ubuntu `python3-gmsh`)
      **and seamsh** (GPL-3.0: README, `COPYING.txt`, classifier; its file headers say LGPL-3.0-or-later, but
      `libseamsh.so` compiles gmsh's `polymesh.c`, GPL-2.0-or-later, so it cannot be LGPL as a whole).
    - Apache-2.0 code may be combined with GPL-3.0 code (one-way compatible; gmsh's "or later" allows GPL-3.0), so
      moby-dick's own files stay Apache-2.0 and the repository (which contains no GPL code) is fine. Until 27 Nov
      2026 every `moby-dick` command loaded gmsh and seamsh, so the training image (with NVIDIA's proprietary
      libraries in the same process) could not be distributed. **Since 27 Nov 2026 (the settled plan of the seamsh
      notes):** gmsh and seamsh are the optional `mesh` extra; only `mobydick.meshing` imports them (`make-ocean-mesh`,
      loaded lazily by the CLI, which says what to install when the extra is missing); training reads graph stores
      with xarray (`mobydick.graphs.graph_store`). The training image (`spack.yaml` without Ubuntu's `gmsh` and
      `python3-gmsh`) holds
      no GPL code and its recipe checks that; `tests/test_mesh_extra.py` and the CI job `core` keep it so. The training
      image itself stays unpublished (NVIDIA's terms: publish the recipe). The mesh image (`containers/mesh.def`,
      micromamba `mambaorg/micromamba:2.10.0`, `containers/mesh-environment.yml`: conda-forge GDAL 3.13.1 and gmsh
      4.15.2 with `python-gmsh`, which has the pip metadata, so `pip install ".[mesh]"` keeps it; PyPI has no aarch64
      gmsh wheel) has no NVIDIA software and can be published as a GPL-3.0-or-later combination with sources and
      licence texts (`/licenses`). It was not built on the laptop (no Apptainer): build it on JUPITER and run the mesh
      tests in it. The CI job `tests` uses the same environment file.
    - Native libraries: GDAL, PROJ MIT; GEOS LGPL-2.1 (dynamically linked: fine); gcc runtime GPL with the runtime
      exception; Spack's and Ubuntu's readline (GPL-3.0) are not linked by GDAL; OpenCASCADE (with gmsh) LGPL-2.1.
    - The base image `nvcr.io/nvidia/jax` is governed by the NVIDIA Software License Agreement and Product-Specific
      Terms for AI Products (`/workspace/license.txt`): check them before sharing `moby-dick.sif` outside the project.
    - `configs/analysis/ocean_regions.toml` (all ocean regions of graph-statistics, passed to the command as an
      argument) is partly adapted from the IHO Sea Areas v3 (Flanders Marine Institute 2018,
      https://doi.org/10.14284/323, CC BY-NC-SA 4.0), so the whole file is CC BY-NC-SA 4.0 (non-commercial,
      share-alike; `LICENSES/CC-BY-NC-SA-4.0.txt`), with the attribution, the changes and each region's source in
      it; the settings (`graph_statistics.toml`) stay Apache-2.0. Marine Regions products are CC BY only since 2019:
      check a dataset's own record.
    - Mesh files are declared CC BY-NC-SA 4.0 in every mesh config (perhaps copied from GraphCast's weights license),
      although their inputs need neither NC nor SA (Natural Earth is public domain; GLORYS bathymetry, used by the
      `bathymetry_*` and `lambrechts` meshes, is under the Copernicus Marine licence, which allows commercial use with
      attribution, and that attribution is missing from their license text). Trained model weights have no declared
      license, and the README does not state the data attributions (Copernicus Marine for GLORYS and WAVERYS, C3S for
      ERA5, CEMS for GloFAS) needed when distributing weights, predictions or derived data. Decisions for the
      maintainer.
<!-- REUSE-IgnoreEnd -->
- Do not commit `moby-dick.sif`, `moby-dick.def` (generated copy), `spack-env/`, `runs/`, `logs/`, `data/`,
  benchmark `results/` or the local `repro/` reproducers.
- Development branch: `develop` (`develop@esiwace3_hackathon` until Nov 2026).
- Slurm accounts (JUPITER booster): `training2647` for small runs (tests, short benchmarks) until it ends on
  31 Dec 2026 or its budget is exhausted; `e-dev-2026d09-119` for large runs (and the downloader), until 28 Feb 2027.
  Both have 1,008,000 core-h on `JUPITER_BOOSTER`; a booster node costs 288 core-h per hour whatever is used (whole
  nodes are charged), i.e. 3500 node-h per project. Check the remaining budget before launching large experiments:
  `jutil project cpuquota -p PROJECT -Z` (`coreh-avail`, `acct-period-end`; updated about daily, so add recent
  `sacct -A PROJECT -X -o JobID,ElapsedRaw,NNodes` usage). On 27 Oct 2026: `training2647` 621k core-h left (~2160
  node-h), `e-dev-2026d09-119` 1.00M (~3490 node-h).
- Budget policy (JSC "Allocation Procedures"): both projects use `acct-mode=fixed`, a one-time quota for the whole
  period with no monthly split, so it can be spent at any time before the period ends; leftovers are lost then. JSC's
  monthly mode (regular projects, not these) spreads the quota evenly over months: available = current month's
  quota + the previous month's leftover; one month may be borrowed from the next (not in the last month) at normal
  priority, beyond that jobs get the lowest priority for the rest of the month. When a quota is exhausted (or
  overdrawn by more than a month), jobs only run when the machine has free capacity, limited to 6 h. The page does
  not say explicitly that the monthly rules are off in fixed mode: that is inferred from `acct-mode=fixed` and from
  `jutil` reporting all usage under the current month.
- Queue: 1-node booster jobs submitted with a 6–12 h limit on 27 Oct 2026 waited ~16 h (reason `Priority`); for
  I/O-only work (e.g. `mksquashfs`), a login node is usually faster to get.
- Temporary files (throwaway scripts, benchmark logs, PR bodies, commit messages): keep them in
  `$PROJECT/claude-work/$CLAUDE_CODE_SESSION_ID/` (`$PROJECT` is `/e/project1/e-dev-2026d09-119`), not in `/tmp` or
  the session scratchpad. `/tmp` is local to each login node, and sessions resumed on another node lose it. The
  session ID stays the same when a session is resumed or compacted, and does not depend on branch or task names; a
  new session gets a new directory, so the logbook records each session's directory. Large data goes to `$FSCRATCH`
  instead; delete a session's directory once its PR is merged.
- Logbook: `docs/logbook.md` records, with date and time (CET), the maintainer's requests, code changes,
  experiments and insights; append entries as work proceeds (CLAUDE.md keeps what stays valid).
- Workflow: one feature branch and PR per task into `develop`; the maintainer reviews on GitHub
  or asks for changes directly. Reply to each review comment once addressed. Keep PR descriptions short (purpose,
  usage, design, verification), without detailed benchmark numbers; keep those here. Commits are authored by the
  maintainer (the git user, no `--author`), with Claude as co-author through the single `Co-Authored-By: Claude …
  <noreply@anthropic.com>` trailer that Claude Code adds.
- Conventions from reviews: no data paths, dataset URLs (e.g. of the ARCO-OCEAN stores), hardware or cluster
  references (JUPITER, ARCO-OCEAN) in code comments, docstrings, config comments or `scripts/` (fine as default values
  and in CLAUDE.md); links to references (papers, documentation, issues) are welcome in comments; `scripts/` must be
  portable, cluster-specific settings live under `clusters/<name>/`; user-specific settings (e.g. AWS profiles) come
  from environment variables, not configs; no backward-compatibility code for formats nobody uses; one library per job
  (e.g. TensorStore for all arrays); prefer simple implementations (no resume or blocking machinery unless failures
  show up).
- Storage quotas (`jutil` also reports compute budgets, see above): `df` shows only the whole filesystem; project quotas (data and inodes, soft and hard limits) are
  shown by `jutil project dataquota -p e-dev-2026d09-119 [-U TB]` (`jutil user dataquota` shows per-user rows without
  limits). Usage is updated a few times a day. Check before writing large data: on 27 Oct 2026 fscratch had 40 TB
  soft / 44 TB hard (8 M inodes), project1 20 / 22 TB (4 M inodes); each standardized store is 5.1 TB.
- Measurements: login nodes are shared (20-core, 143 GiB cgroup quota per user), so run only short, relative
  experiments there and longer ones on booster nodes; peak RSS is `VmHWM` in `/proc/self/status` (`ru_maxrss` was
  inconsistent).
