# The mesh hierarchy and its steps

What the production model's meshes and message passing steps are based on (`configs/training/production_run.toml`): a 20 km mesh
and an 80 km one, with `gnn_msg_steps = [8, 8, 8]`, i.e. 8 steps on the fine mesh, 8 on the coarse one, 8 more on the fine one, 512
values per node and 256 per edge. Decided on 31 Dec 2026, the values per edge on 1 Jan 2027. **Nothing here was trained at 0.25°:** the skill was measured at 1°, the memory at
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

`model.edge_latent_size = 256` in the training configurations: against 512, `[8, 8, 8]` takes 10 GiB less on the device, 37.2 GiB per GPU on the host instead of 64.0, which most
likely do not fit in a node, and 38 % less time. Measured with one day of input, as a state, and without training on several steps; not with the present inputs.

## Memory at 0.25°

`[8, 8, 8]` with two days of input (`docs/model-inputs.md`), interpolating decoder, step inputs in 8 bits on the host (`offload_step_inputs`,
`compress_step_inputs`), no chunks of edges, one window per GPU, synthetic fields. Planned by XLA for the 80–85 GiB that a GH200 leaves to a training, and run on
an A100 where it fits (one autoregressive step):

| Values per edge | Device, 1 step | Device, 6 steps | Host, per GPU | Time of an update on 1 step |
|---|---|---|---|---|
| **256** | 49.0 GiB | 64.9 GiB | 37.2 GiB | 10.4 s |
| 512 | 59.4 GiB | 76.2 GiB | 64.0 GiB | 16.7 s |

`[4, 10, 4]` with 512 values: 66.1 GiB on one step, 75.7 on 6, 35.8 on the host.

- **It fits on the device** at every step of the curriculum. `production_run.toml` leaves the chunks of edges off, faster; if the last phases run out of memory, set
  `policy.edge_chunk_size=262144`.
- **XLA takes more of the host than it plans.** Its pool grows by doubling until an allocation fits, up to `XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB` (64 by default): with a limit of
  100, both 37.2 and 64.0 GiB took about 67 GiB per process. A limit just above the plan avoids it: with 39 the same updates took about 41, at the same speed, after batches of
  up to 12 days too, the windows of the rollouts. `clusters/jupiter/.env` sets 39. Larger plans (the log reports them) then fail with `RESOURCE_EXHAUSTED`: raise it.
- **The host is still the tight side.** In the benchmarks of Oct 2026 about 290 GiB of a node of four GPUs were free without Grain workers and with little offloading. The pools would take about
  165 of them (270 with 512 values, which leaves almost nothing), and the longer windows of training and rollouts come on top. Hence no workers and one sample ahead.
- **Cost on JUPITER** (estimated): the 45,000 updates of the curriculum cost as much as 64,000 on one autoregressive step, plus 3 % for validation. A GH200 was
  1.5 to 2.3 times faster than an A100, so an update takes 4.5–7 s: 650–1,050 node-hours on 8 nodes, 3.5 to 5.5 days.

To be measured on one node before any long training (TODO.md).
