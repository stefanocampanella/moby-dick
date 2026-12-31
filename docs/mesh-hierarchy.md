# The mesh hierarchy and its steps

What the production model's meshes and message passing steps are based on (`configs/training/production_run.toml`): a 20 km mesh
and an 80 km one, with `gnn_msg_steps = [8, 8, 8]`, i.e. 8 steps on the fine mesh, 8 on the coarse one, 8 more on the fine one, and 512
values per node and edge. Decided on 31 Dec 2026. **Nothing here was trained at 0.25°:** the skill was measured at 1°, the memory at
0.25° with synthetic fields.

## Reach

The reach is how far a grid point's input spreads in one prediction, i.e. in one day: the distance to the grid points it changes, over 64 to 256 sampled
points ("farthest" is the median over the points of the farthest one).

| Meshes | Steps | Mean | Farthest | Updates of edges per prediction |
|---|---|---|---|---|
| 120 km (1° data) | `[8]` | 577 km | 1,050 km | 4.3 M |
| 120 km (1° data) | `[16]` | 1,070 km | 1,984 km | 8.5 M |
| 120, 300 km (1° data) | `[2, 8, 2]` | 1,427 km | 3,054 km | 5.2 M |
| 120, 300 km (1° data) | `[4, 8, 4]` | 1,689 km | 3,583 km | 7.4 M |
| 20 km | `[8]` | 110 km | 176 km | 52 M |
| 20, 80 km | `[4, 10, 4]` | 613 km | 1,066 km | 59 M |
| **20, 80 km** | **`[8, 8, 8]`** | **622 km** | **1,064 km** | **110 M** |
| 20, 80 km | `[12, 6, 12]` | 628 km | 1,064 km | 160 M |
| 20, 80, 320 km | `[4, 4, 8, 4, 4]` | 1,710 km | 3,473 km | 61 M |

## Skill at 1°

Runs of 5,000 updates at batch 32, one seed, with the best optimizer settings of `docs/optimizer.md` and the present layer normalizations.
The changes are against 120 km × 8, whose second seed gives the size of the noise.

| Meshes, steps | Validation loss | 10 days | Time of an update (one A100 per window) | Planned memory |
|---|---|---|---|---|
| 120 km, `[8]`, prototype (two seeds) | 0.04474, 0.04478 | 0.6565, 0.6562 | 0.59 s | 14.7 GiB |
| 120 km, `[8]`, code of the hierarchies | 0.04461 | 0.6561 (−0.1 %) | 0.47 s | 12.0 GiB |
| 120, 300 km, `[4, 8, 4]` | 0.04470 | 0.6564 (0.0 %) | 0.81 s | 16.2 GiB |
| 120, 300 km, `[4, 16, 4]` | 0.04478 | 0.6567 (0.0 %) | 1.09 s | 21.0 GiB |
| 120, 300 km, `[2, 8, 2]` | 0.04578 | 0.6665 (+1.5 %) | 0.61 s | 13.8 GiB |

- **More reach brings nothing at 1°:** three times the reach of one mesh with 8 steps, for the same loss at every lead time. In the first runs (25 Dec 2026)
  the hierarchy was 4 % better than one mesh; that was with the old layer normalizations and optimizer, and is gone.
- **The steps on the fine mesh set the skill:** half of them cost 1.5 % over 10 days, whatever the coarse mesh does.
- **The coarse mesh is used all the same:** without its correction, the trained `[4, 8, 4]` is 6.2 % worse over 10 days. The model then
  relies on it, but one trained without it does as well.

## From there to 0.25°

- **Assumption** (the maintainer's): a model at 0.25° needs no more reach than one at 1°, as both predict one day. On a 20 km mesh 8 steps reach 176 km only,
  so a coarse mesh is needed to get back to about 1,050 km.
- **Two levels are enough for that**, and leave the steps for the fine mesh: `[8, 8, 8]` has the reach of 120 km × 8. `[4, 10, 4]` has it
  too at half the cost, but with half of the fine steps; more fine steps do not fit in host memory (below).
- **A third level has no support:** its reach brings nothing at 1°, and the daily changes of `zos` at large scales, those of the barotropic
  adjustment, are the same in the data at 0.25° and at 1° (means over 5°: 1.34 cm in both, six pairs of days). The 15 % of variance that 0.25° adds is at scales below 1°.
  We found no strong evidence in the papers on hierarchical models either (MultiScale MeshGraphNets, [arXiv 2210.00612](https://arxiv.org/abs/2210.00612),
  gives no rule for the steps).
- **Against it:** on the 0.25° data, in Nov 2026, with the code of the time, the icosahedral multi-mesh was 16 % better than a 50 km mesh on
  `zos`, and worse on everything else. To be settled by runs at 0.25° (TODO.md).

## Values per edge

120 km × 8 at 1°, nodes always with 512 values, one seed, against 512 values per edge:

| Values per edge | Validation loss | 10 days |
|---|---|---|
| 128 | +2.6 % | +1.5 % |
| 256 | +1.0 % | +0.5 % |

Fewer values per edge would save memory (20, 80, 320 km with 256: 14 GiB of device memory and 41 % of the host's), but `[8, 8, 8]` fits with 512.

## Memory at 0.25°

`[8, 8, 8]` with 512 values per edge, interpolating decoder, step inputs in 8 bits on the host (`offload_step_inputs`,
`compress_step_inputs`), one window per GPU, synthetic fields. Planned by XLA for the 80–85 GiB that a GH200 leaves to a training, and run on
an A100 where it fits (one autoregressive step):

| Autoregressive steps | Edge chunks: device | time | No chunks: device | time |
|---|---|---|---|---|
| 1 | 50.9 GiB | 18.3 s | 57.2 GiB | 16.9 s |
| 4 | 66.1 GiB | | 68.0 GiB | |
| 6 | 70.1 GiB | | 72.3 GiB | |

- **It fits on the device**, with and without chunks of edges, at every step of the curriculum. `production_run.toml` leaves the chunks off, which is 8 % faster.
  Near the limit XLA saves memory by recomputing: without that, 6 steps take 73.5 GiB with chunks and 83.3 without. If the last phases are slow or run
  out of memory, set `policy.edge_chunk_size=262144`.
- **The host is the tight side:** 64.0 GiB per GPU at any number of autoregressive steps, 275 GB per node of four, where 230–300 GB were free without Grain workers in the
  benchmarks of Oct 2026 (other variables): **it may not fit**. Hence no workers and one sample ahead in `clusters/jupiter/.env`, and a higher limit for XLA's host memory. The windows of
  11 days of the rollouts come on top. `[4, 10, 4]` would take about half as much.
- **Cost on JUPITER** (estimated): the 45,000 updates of the curriculum cost as much as 64,000 on one autoregressive step, plus 3 % for validation. A GH200 was
  1.5 to 2.3 times faster than an A100, so an update takes 7–12 s: 1,100–1,800 node-hours on 8 nodes, 5.5 to 9 days. Most likely about 8 s, 1,200
  node-hours and 6 days.

To be measured on one node before any long training (TODO.md).
