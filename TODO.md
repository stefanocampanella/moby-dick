# TODO list

Open items by area, with their priority. A finished item moves to **Done** at the end, newest first, as one line
starting with the date it was finished, followed by what was done and, when known, the PR or the report.

## Core
* Make the data at 0.25° and retrain: `download`, `compute-mask`, `compute-climatology`, `make-training-store`,
  `compute-scales` (done at 1° on 23 Dec 2026, CLAUDE.md), then the graph stores with the new mask. Measure the speed of
  reading the Icechunk repository from a login node first: the copy is about 10 TB uncompressed, and the training store
  as much. Then the baselines (`demo_5000`, `production_run`) with their errors by year and for the polar caps
  (`moby-dick evaluate`), and delete the v1 stores. Rebuild the image first (icechunk). **EXTREME PRIORITY**
* Download the 0.25° data on Leonardo: the serial partition, the only one with internet, stops jobs after 4 hours, and the
  copy takes about 9 at the speed measured at 1°. `download` needs to go on from where a job stopped (or the Icechunk
  repository copied first, on the data mover). Check the quotas: 1 TB in each of `$WORK` and `$FAST`. **HIGH PRIORITY**
* Anomalies against raw fields: `clusters/jupiter/slurm/representation_study.sh`, at 1° with both precisions, then at 0.25°
  on the 50 km mesh × 16 (65–80 node-h; check the memory: the mesh has 29 % more vertices than before 16 Dec 2026).
  **HIGH PRIORITY**
* Ablations, once the baselines exist: the climatology without a trend, K.
* Deferred until the baselines' errors by year exist:
  * the bias that a linear trend leaves near the bottom (about one interannual standard deviation after 2019);
  * the rivers of ARCO-OCEAN v2.1;
  * sea ice back among the targets (in v2 as `siconc`, `sivol`, `usic`, `vsic`; two features, as for `tp`).
* GPU memory and decoder at 0.25°, on JUPITER (code and 1° numbers: #47–#54, CLAUDE.md, "Measurements of the memory
  controls"). **HIGH PRIORITY**
  * Memory and time per step at 50 km × 16 (`memfit`, whose limits predate the stack; about 50 GiB expected with the
    defaults on one autoregressive step and 61 on 4, and more on the 6 of `production_run.toml`; 19 more with the GNN decoder): each decoder, `compress_step_inputs`, then with `offload_step_inputs` (its cost on GH200 against 75–90 % on A100), `edge_chunk_size`, then
    the finest mesh that fits (20 km × 8 needs offloading, 60–74 GiB of host memory per GPU,
    so `XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB` above 64, and may not fit in the node's: measure it first, with 0 workers).
  * `production_run.toml` (20 and 80 km, `[8, 8, 8]`), with and without edge chunks, before any long training: on one node with 0 workers, a few
    updates on 1, 4 and 6 autoregressive steps and one 10-day rollout. Time per update and host memory left (estimates in `docs/mesh-hierarchy.md`).
  * `devices_per_window = 2` and `4` without offloading, against one device per window with it, on the same node: memory and time per update
    (`docs/graph-partitioning.md`; on A100s 2.4 and 3.9 times faster). Then the number of nodes, as the global batch is divided by it, and whether production uses it.
    `moby-dick evaluate` on groups of devices, if a mesh needs them.
  * Skill of `decoder = "interpolation"`, the default, against `gnn` at 50 km × 16, 2 seeds (at 1° they
    tie on one mesh in the long run, and it wins by 3 % in a hierarchy, one seed each).
  * `[8, 8, 8]` against `[4, 10, 4]` (same reach, half the cost), against one mesh and against a third level of 320 km, `zos` above all, in trainings
    of at least 5,000 steps. At 1° a hierarchy gains nothing over one mesh (`docs/mesh-hierarchy.md`), but the icosahedral multi-mesh improved
    it by 16.7 % over 50 km × 16 (8 Nov 2026) and lost 10–31 % on the other targets for lack of ocean resolution.
* Publication of the production model, in `s3://ogs-arco-ocean/moby-dick/leviathan/res=0p25/` (hosted there, not part of ARCO-OCEAN; `graph.zarr` is there since
  31 Dec 2026: train on that copy, as meshes made elsewhere may differ). **HIGH PRIORITY**
  * `climatology.zarr`, `scales.zarr` and `model.zarr`, from JUPITER; licence of the parameters (CC BY-NC-SA 4.0 in `production_run.toml`, CC BY 4.0
    planned). A command that makes forecasts. Versions.
  * With the parameters: document here which climatology and dataset snapshot the model was trained with (it takes anomalies, so it needs them).
* The experiments behind the design choices, again, with JUBE, once the refactoring, improvements and optimizations are done. A choice of
  architecture must be in the original GraphCast, or have numbers of ours, or strong evidence in the literature. JUBE only has benchmarks of
  speed and memory today, on JUPITER. With the final code and at least two seeds: the interpolating decoder against `gnn` (one mesh and a
  hierarchy), hierarchies against one mesh, the layer normalizations before and after the MLPs, the activations, equal depth weights, weight
  decay on the weights only, the autoregressive steps. **HIGH PRIORITY**
* Inputs of the production model (`docs/model-inputs.md`; two days in the VECM form since 1 Jan 2027, one seed): a second seed; 256 values per edge against 512 with these inputs,
  after the multi-step phase (`docs/mesh-hierarchy.md`: +0.5 % over 10 days with one day of input). Forecasts from an operational analysis, as part of the gain may come from
  the reanalysis' weekly assimilation cycle. **HIGH PRIORITY**
* Fields fitted on the meshes and projected back to the grid, with the reconstruction errors (the ideas of the ICLR25
  proposal). (Medium priority)
* Clean-up of the GNN layers, which changes the parameter tree: the GNN decoder has parameters for updating the mesh
  nodes that nothing uses, and the split layers of an MLP have one bias per argument, of which only the sum matters, and
  initial values scaled to one argument's size instead of all. (Low priority)
* Update the four notebooks on the meshes (`check_mesh`, `mesh_comparison`, `multiscale_meshgraph`, `spilhaus`): they
  import the module paths from before the subpackages refactoring (16 Dec 2026, #23) and read `.msh` files;
  `mesh_comparison` goes OOM. Integrate and revise those that explain mesh generation. (Medium priority)
* Curriculum (`docs/training-curriculum.md`, measured at 1° on 27 and 28 Dec 2026): at 0.25°, how much small-scale variance the forecasts lose
  with 4 and 6 autoregressive steps, and the memory of 6; a learning rate above 3e-5 in the last phase, the highest tested. **HIGH PRIORITY**
* Optimizer settings for a long run (`docs/optimizer.md`): learning rate, weight decay (0.2 to 0.6), clipping and warmup from runs of 20,000
  steps at 1°, then `production_run.toml`. **HIGH PRIORITY**
* Launchers that queue a run again when it stops at the time limit (status 75). (Medium priority)
* On JUPITER: time and memory with `layer_norm_kernel = "transformer_engine"` (8 % faster and 5 GiB less at 50 km × 16 on an A100). The base
  image has the library for Arm processors; the log warns if its kernels do not run. (Medium priority)
* On JUPITER at 0.25°: host memory and time of the 10-day rollouts of the validation (windows of 11 days) and of
  `autoregressive_steps` above 1. **HIGH PRIORITY**
* Rollouts in `moby-dick evaluate`: errors by lead time in the units of the fields, beside persistence. (Medium priority)
* Noise injection in the inputs (`autoregressive.Predictor` has `noise_level`, unused). (Medium priority)
* Use a different GNN to encode processor mesh boundaries, exclude boundaries from processor message-passing steps.
  (Medium priority)

## Checks and improvements
* On JUPITER, after the refactoring PRs (#9–#26). **HIGH PRIORITY**
  * Build the training image (once anyway after #23: the old console script fails on the new sources) and the mesh
    image (`containers/mesh.def`, no NVIDIA software, GPL-3.0-or-later); run the tests in both (done on Leonardo, x86-64,
    on 24 Dec 2026).
  * Regenerate the graph stores with the mesh configs of 16 Dec 2026 (20 km coastline, CLAUDE.md, Meshes): graph files
    from before 17 Dec 2026 (NetCDF) are no longer read (#26). Then check the GPU memory of `production_run.toml` on
    the new `uniform_50km` (234,287 vertices, +29 %; memfit) and rerun the JUBE baseline before comparing step times or
    losses with earlier runs.
  * Check the coastline copy (`data/geometry/ne_10m_coastline`): `VERSION.txt` 5.0.0-pre9, as on the laptop
    (CLAUDE.md, Meshes, "Coastline version"). (Low priority)
* Licensing (audit of 12 Nov 2026, details in CLAUDE.md, Repository notes, Dependencies). **Medium priority**
  * Read NVIDIA's container terms (`/workspace/license.txt` in the image) before sharing `moby-dick.sif` outside the
    project.
  * Decide the license of the mesh files (CC BY-NC-SA 4.0 in every mesh config without a reason from the inputs) and of
    trained weights; add the Copernicus Marine attribution to the meshes made from GLORYS bathymetry (`bathymetry_*`,
    `lambrechts`) and the data attributions (Copernicus Marine: GLORYS, WAVERYS; C3S: ERA5; CEMS: GloFAS) to the
    README.
  * Ask seamsh's maintainer to fix its license statements (LGPL headers, GPL README and COPYING; `polymesh.c` from
    gmsh makes the library GPL).
* Ocean points and seas the meshes leave out (CLAUDE.md, Meshes). **HIGH PRIORITY**
  * Connect the enclosed seas to the ocean. Since the mesh configs of 16 Dec 2026 (20 km coastline, seeds), the
    Mediterranean, Baltic, Black Sea, Sea of Azov and Sea of Marmara are separate pieces of the uniform meshes: their
    points have mesh vertices, but no message passes between them and the ocean (before, the Black Sea was 28–30 steps
    from the Aegean through the 3 km elements of the refined straits). Options: long-range edges across the straits,
    or the hierarchical processor (Core).
  * Bring into the mesh domain the grid points too far from the mesh to be decoded (5,100–6,200 per uniform mesh:
    coastal channels, fjords, ice-shelf fronts). Since #22 (16 Dec 2026) they are out of the loss and predicted as
    their input, as if out of the training mask.
* Investigate training using large batch sizes, determine new learning rate. (Medium priority)
* Investigate why the compilation time increase with the number of JAX processes. (Low priority)
* Run the Grain profiler (execution summary per stage) for the store layouts (zarr v2, v3, their SquashFS images) and
  add it to the benchmark reports. The loader no longer limits training, so this is for comparison, not tuning.
  (Low priority)
* Simplify SLURM scripts by forwarding arguments to Python CLI, without building flags using getopt. (Medium priority)
* Icosahedral M7 (163,842 nodes, ~55 km, ~125,000 ocean-connected) × 16 against 50 km × 16, to separate resolution
  from coastline alignment. (Medium priority)
* Ablate the edge-direction fix (`0473751`): the baselines improved by ~8 % between the mesh study (Oct 2026) and
  8 Nov 2026 with the same config. (Medium priority)
* Solve protobuf gencode warnings (`clusters/jupiter/.env` has a commented-out `PYTHONWARNINGS` that hides them).
  (Medium priority)
* Simplify `xarray_jax.py` with the Python array API standard: JAX arrays implement it, so xarray can hold them
  directly, without `JaxArrayWrapper`, `wrap`/`unwrap` or the wrapping in `apply_ufunc` (the custom constructors would
  remain only for dynamic coordinates). Xarray-JAX, a standalone package derived from GraphCast's `xarray_jax`, did
  this: https://github.com/mishasinitcyn/Xarray-JAX/pull/4 (closes issue #1 there). Inside `jax.jit`, numpy functions
  are then no longer redirected to `jax.numpy` (e.g. `np.abs` on a traced array fails): use operators, built-ins or
  `xarray_jax.apply_ufunc` with the `jax.numpy` function, and check every caller.
* Experiment with typed graphs context (i.e., a global graph attribute which might embed variables as year_progress).
* Investigate why JAX initialization gets logged twice, on stdout and stderr, in training (`training/loop.py`).
  (Low priority)
* Implement a script that produces a shapefile with an equilateral triangle with some edge length at the south pole,
  then use the `mobydick.meshing` functions to produce a mesh pretending that was the coastline. Then vary the edge
  length and check the mesh quality metrics, one should see some peaks corresponding to geodetic polyhedra.
  (Low priority)
* Revise older code to use Python logging properly and check that expensive format strings are not interpolated.
  (Low priority)
* Parked (16 Dec 2026): drop encoder edges that cross land, so that a node does not see across an isthmus, peninsula
  or island. Feasible (Natural Earth land polygons, shapely, south-polar stereographic plane, 36 s per hierarchy), but
  on `hierarchy_50km` edges across land at least 20 km wide are rare (17 of 1.02 M grid → mesh0 edges, 0.8 % of the
  coarsest encoder); method and numbers in CLAUDE.md (Meshes, "Encoder edges across land"). Reconsider for the
  hierarchical processor. (Low priority)

## Tests, documentation and data
* Add utilities and a notebook to inspect (plot) the encoder and decoder graphs; `moby-dick graph-statistics` gives
  their statistics. **HIGH PRIORITY**
* Documentation: most of it is missing or outdated; set it up with Sphinx and add its generation to GitHub CI.
  (Low priority)
* Add a proof that geodetic polyhedra are optimal (i.e., they maximize the volume-length metric, which
  `graph-statistics` no longer computes since 15 Dec 2026). (Low priority)
* Add a proof of the algorithm sketched in `graphs/pruning.py`. (Low priority)
* Add animation and plot routines to `plotting.py`. (Low priority)
* Merge into main branch. (Low priority)

## Long-term goals

* Implement smoothing (Gaussian blurring) within the dataloader, as an alternative to different dataset resolution, as
  they do in Samudra.
* Investigate the potential of computing advection terms for tracers explicitly, or other techniques that take tracer
  gradients into account.
* Investigate the potential of bilinear forms for feature augmentation (bilinear MLPs: no gain, 25 Dec 2026).
* Implement the CPRS-based losses and code for ensemble generation (conditional layer normalizations, as in
  adaspeech/aifs-cprs, and sharding).
* Investigate the impact on performance of free-running vs reanalysis datasets, spatial and temporal resolution,
  hyperparameters, mesh-size, and input normalizations in a controlled experiment.
* Experiment with typed graphs, especially for coastline boundary conditions (i.e., use a typed graph connecting
  GLOFAS only to processor graph boundary nodes). (Low priority)
* Create a similar model for Mediterranean sea biogeochemistry, it should require minimal changes to download scripts
  and model code. However, more thinking is needed on how to deal with open boundaries. (Low priority)
* Implement pipeline-parallelism for the autoregressive predictor. (Medium priority)
* Implement the algorithm sketched in `graphs/pruning.py`, then implement a derived predictor class that does domain
  decomposition and measure memory consumption of the graph pruned version. (Low priority)
* Implement latent space rollout.

## Done

* 30 Dec 2026: graph stores with neighbouring nodes close in memory and edges sorted by receiver, 3–5 % faster steps (CLAUDE.md, "Graph stores").
* 30 Dec 2026: layer normalizations by Transformer Engine as an option (`policy.layer_norm_kernel`; CLAUDE.md, "Memory controls").
* 30 Dec 2026: layer normalizations before and after the MLPs of the message passing steps, 1.3 % better over 10 days at 1° (`docs/optimizer.md`).
* 27 Dec 2026: `asinh` of the inputs compared at 1°: no gain (CLAUDE.md, "Normalization").
* 25 Dec 2026: gated activations tried (SwiGLU, bilinear, QRes) at 1°: no gain over swish with equal parameters, which
  stays (CLAUDE.md, "Activations").
* 24 Dec 2026: GPU memory of Leviathan and hierarchies (#47–#54), measured at 1° on Leonardo: step inputs offloaded to
  host memory, edge embedders in chunks, node projections before the gather, an interpolating decoder in latent
  space, hierarchies as V-cycles, graph statistics along them.
* 23 Dec 2026: normalization redesigned (#36–#45): a local copy of ARCO-OCEAN, climatology with a linear trend and scales
  computed by moby-dick, anomalies or raw fields normalized per variable and level, precipitation as two log-based
  features, `--set` for ablations, `moby-dick evaluate`; the choices documented in jupytext notebooks. Instead of the
  statistics per cell of ARCO-OCEAN, which it no longer publishes, the caps, the floors and the night rule.
* 17 Dec 2026: the data pipeline on ARCO-OCEAN v2 (#30–#35): Icechunk inputs with their snapshots recorded, v2
  variables and `seafrac` masks, sea ice left out, one store layout, `tp` as a hurdle, `ssrd` 0 at night, TOA in the store,
  a test period (2024-01 → 2026-06), tendency_std over the training years, no cap on z, sea-area loss weights.
* 17 Dec 2026: dropped: a sea-ice loss for zero-inflated variables (moby-dick no longer trains on sea ice; v2 keeps it).
* 17 Dec 2026: reduced-resolution ARCO-OCEAN exists upstream (v2 at 0.5° and 1°, `res=0p5`, `res=1p0`).
* 17 Dec 2026: saved models hold the model's settings and parameters (#25; Zarr v3 since #26); the graphs stay in
  their graph store and the residual scales in tendency_std (decided).
* 30 Nov 2026: accumulated variables consistent in ARCO-OCEAN v2 (the ERA5 accumulation offset of v1 is gone): in
  use once moby-dick moves to v2.
* 27 Nov 2026: seamsh v0.6.0+fork's features adopted: seeds, lost-seed warnings, `optimize`, and hierarchy configs
  with each level's own coastline coarsening and seeds (#14; since 16 Dec 2026 one coastline per config, #21); nodes in
  no triangle need no removal: there is no `.msh` reader, and `make-ocean-mesh` writes only the nodes of the
  triangles.
* 27 Nov 2026: GPL code is out of training: gmsh and seamsh are the `mesh` extra, imported only by `make-ocean-mesh`.
* 11 Nov 2026: one-way coastline edges in the processor: `faces_to_edges` now appends the reverses of boundary edges;
  with the encoder radius from the longest triangle edge, no measurable effect on skill (jobs 2841380–2841383).
* 8 Nov 2026: graph statistics: `moby-dick graph-statistics` (all graphs of one mesh or a hierarchy: nodes, edges,
  degrees, edge lengths; processors: components, diameter, shortest paths, triangle quality; coverage of each pair of
  levels), summary tables on stdout and a described JSON; the mesh quality metrics (volume-length until 15 Dec 2026).
* 8 Nov 2026: icosahedral multi-mesh trained against the ocean meshes: 9.8 % worse than 50 km × 16 at 16 steps,
  better only for `zos` (`docs/jupiter-hackathon/results/ico_vs_ocean-2026-11-08`); since 6 Nov 2026
  `make-icosahedral-mesh` writes it on the WGS84 ellipsoid, usable as the graphs of a training config.
* 8 Nov 2026: a model-specific package and a registry of models: Leviathan in `mobydick.leviathan`, `mobydick.models`
  (b345dec, 104cde9; the rest of the code in subpackages since 16 Dec 2026, #23).
* 8 Nov 2026: README rewritten with the current status (kept up to date by each PR since).
* 8 Nov 2026: CI on GitHub Actions; the tests inherited from GraphCast ported to pytest (Nov 2026), which the image
  has since 27 Oct 2026.
* 6 Nov 2026: mesh nodes are embedded from their positions only: GraphCast's zero padding to the grid nodes' number of
  features was not needed (same losses and step times).
* 6 Nov 2026: PGLE: no gain. The train step is compiled ahead of time, which automatic PGLE skips; the "Found 0
  instructions" warnings came from one-operation modules. Called through jit, the step gets a full profile but is no
  faster on 1 or 4 nodes (120 km x 8), for ~25 s of startup. See `clusters/jupiter/.env`.
* 4 Nov 2026: preemption: Orbax saves at a sync point after SIGTERM (sent 2 minutes before the time limit by
  `train.slurm`), Grain workers ignore SIGTERM, and the run exits with status 75; resume with `--continue`.
* 4 Nov 2026: checkpoints: parameters and optimizer state reach Orbax as JAX arrays (no numpy conversion); metrics are
  converted only when saved or logged, and TensorBoard writes on process 0 only.
* 30 Oct 2026: number of training steps: estimated from GraphCast's schedule and the dataset (about 100-200 epochs),
  see `configs/training/production_run.toml` and the 29 Oct report.
* 30 Oct 2026: shape mismatch on retrieval and recompilation: not reproduced with the current code and tests.
* 30 Oct 2026: retrained on finer meshes (mesh × message passing study, 29–30 Oct 2026): 50 km × 16 became the
  production configuration.
* 29 Oct 2026: dataloader performance measured (JUBE loader sweep at 50 levels, all store layouts and Grain settings):
  compute bound.
* 29 Oct 2026: validation loss on held-out windows during training.
* 28 Oct 2026: the dataloader reads the single standardized anomaly store written by `moby-dick download`
  (normalization with climatology and anomaly_std done once, PR #1), instead of dataset, climatology and anomaly_std;
  the training mask is written by `moby-dick download-mask`; Grain workers reopen the store.
* 26 Oct 2026: the downloader writes zarr v2 and sharded zarr v3 stores.
* 21 Oct 2026: learnable Fourier features replaced with fixed `sin` and `cos` encodings, concatenated.
* 19 Oct 2026: dataset downloading and post-processing streamlined into a single operation, in the separate package
  arco-make.
* 17 Oct 2026: train script with CLI and documentation (`clusters/jupiter/slurm/train.slurm`, `scripts/train.sh`).
* 2 Oct 2026: Apptainer image from the NVIDIA JAX container (before the ESiWACE JUPITER hackathon).
* 15 Apr 2026: the proof-of-concept model trained.
* 15 Apr 2026: 'start-fresh' bug fixed (if start-fresh is false and there are no checkpoints, none is restored).
* 15 Apr 2026: the dataloader allows a subset of dates (used in validation) but not slices (selected outside it, on the
  dataset).
* 30 Mar 2026: `optax.schedule.warmup_cosine_decay_schedule` instead of chained schedules.
* 24 Mar 2026: `oceanbench` in the dependencies.
* 24 Mar 2026: `init` and `train` merged: training starts from the configs, not from an initial checkpoint.
* 24 Mar 2026: dataset split for training and validation.
* 24 Mar 2026: mask and artifacts moved to GPU memory once.
* 24 Mar 2026: training code moved to `training_utils.py`.
* 24 Mar 2026: Grain's `Dataset` interface instead of `Dataloader`, with performance autotuning against OOM.
* 18 Mar 2026: parameters checkpointed as they are, without the `jax.device_get` that worked around Grain workers
  failing on released SharedMemoryArrays (6765d43); the failure has not come back, with Grain workers in every run
  since (e.g. the mesh study, the preemption tests).
* 18 Mar 2026: the random key is no longer checkpointed (6765d43; since 6 Nov 2026 the keys come from the seed and the
  step, `jax.random.fold_in`).
* 6 Mar 2026: checked that checkpointing the dataloader state does not dump large datasets on disk.
* 5 Mar 2026: hostnames in the log file names (some nodes might be faulty).
* 5 Mar 2026: warnings filtered, day_of_year_sin/cos skipped in the normalization warnings.
* 2 Mar 2026: level weights from depth.
* 2 Mar 2026: each process logs independently (`cli_utils.py`).
* 28 Feb 2026: argument buffer donation tried.
* 28 Feb 2026: memory consumption checked without scan.
* 28 Feb 2026: per-variable weights as in GraphCast.
* 28 Feb 2026: restart from checkpoints, with the dataloader state.
* 27 Feb 2026: the dataloader uses multiple workers, which reduces the training bubble.
* 7 Feb 2026: training loop with Optax, checkpointed with Orbax, metrics logged to TensorBoard.
* 6 Feb 2026: Fourier features for nodes and edges investigated and the embedder revised (see
  https://bmild.github.io/fourfeat/index.html).
* 4 Feb 2026: the functions of `model_utils.py` use the GIS utilities; edge length and azimuth computed with them, the
  azimuth added to the edge features.
