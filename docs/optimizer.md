# The optimizer's settings and the depth weights

What the settings of `[optimizer]` and the weights of the depth levels in the loss are based on. Everything below was measured at 1°
(27–30 Dec 2026), in runs of 5,000 steps. The values in `production_run.toml` are still those from before (GraphCast's): the best ones may
change with the length of the run, and longer runs are planned.

## What is fixed in the code

- **Weight decay acts on the weight matrices only**, as in GraphCast ([Lam et al. 2022](https://arxiv.org/abs/2212.12794), supplement,
  section 4.5), not on biases nor on the scales and offsets of the layer normalizations. Decay pulls a parameter towards 0, but the
  scales start at 1 and set the size of every update of the latent state: with decay on everything their root mean square fell to 0.77
  (decay 0.1) and 0.30 (0.3) in 5,000 steps.
- **All depth levels weigh the same.** Weights falling linearly with depth, as before, were taken from GraphCast's
  pressure weights and had not been tested on the ocean.

## Measurements

120 km × 8, interpolating decoder, batch of 32, one seed unless stated. The reference has a peak learning rate of 1e-3, 500 steps of
warmup, decay of 0.1 on everything, clipping at 32 and linear depth weights. The 10-day loss (64 windows) has the linear depth weights in
every row, so that all rows compare. "After the filter" removes the gain that comes from smoother forecasts (`docs/training-curriculum.md`).

| Change from the reference | 10 days | After the filter | First day |
|---|---|---|---|
| Second seed | +0.1 % | +0.1 % | +0.2 % |
| Learning rate 3e-4 | +8.6 % | +8.6 % | +16.9 % |
| Learning rate 2e-3 (two seeds) | −1.3, −1.3 % | −1.4, −1.4 % | −2.9, −2.8 % |
| Learning rate 4e-3 | +0.3 % | +0.2 % | 0.0 % |
| Warmup of 100 steps | +1.0 % | +0.9 % | +1.7 % |
| Warmup of 1,500 steps | −1.0 % | −1.0 % | −1.6 % |
| Second Adam decay rate 0.99 instead of 0.95 | +0.2 % | +0.2 % | +0.3 % |
| Clipping at 0.1 | 0.0 % | −0.1 % | −0.2 % |
| Clipping at 0.04 | −0.4 % | −0.5 % | −0.6 % |
| Decay 0.01 | +1.4 % | +1.3 % | +2.5 % |
| Decay 0.3 | −2.4 % | −2.3 % | −3.6 % |
| Decay 1.0 | −2.2 % | −1.8 % | +1.4 % |
| 2e-3 and decay 0.3 | −3.9 % | −3.8 % | −5.5 % |
| 2e-3, decay 0.3, clipping at 0.04 (two seeds): **A** | −4.9, −5.0 % | −4.7, −4.9 % | −7.0, −7.2 % |

The gains of the learning rate, decay and clipping add up, and none is smoothing. Clipping at 32 never acts: the largest gradient norm is
1.5, the typical one 0.04. Stronger decay lowers the training loss as well, so it does not act against overfitting.

**Depth weights**, in A:

| Weights | 10 days, against the reference | Squared error of the first day, against A |
|---|---|---|
| Linear in depth (A) | −4.9 % | |
| Equal: **B** | −4.7 % | 1 to 3 % worse above 700 m, up to 9 % better below 2,000 m |
| Linear, a tenth below 2,000 m | −3.3 % | 1 to 4 % better above 700 m, 6 to 21 % worse below 2,000 m |
| Square root of the thickness | +6.0 % | 45 to 54 % worse above 100 m |
| Square root of the thickness, a tenth below 2,000 m | +1.0 % | 25 to 28 % worse above 100 m |

Linear and equal weights are within 0.2 % of each other, so the simpler ones stay. No setting is left for them.

**What decays**, in B (validation loss on one step, against B; two seeds of A differ by 0.2 %):

| Decay on | Decay | Validation loss | 10 days | First day |
|---|---|---|---|---|
| Everything (B) | 0.3 | 0.04624 | | |
| Everything | 0.6 | +3.1 % | +0.2 % | +3.3 % |
| Weights and biases | 0.3 | +0.5 % | +0.7 % | +0.4 % |
| Weights | 0.1 | +4.4 % | +3.5 % | +4.5 % |
| Weights | 0.3 | +0.8 % | +1.2 % | +0.7 % |
| **Weights** | **0.6** | **−1.3 %** | **−1.0 %** | **−1.3 %** |
| Weights | 1.0 | −0.8 % | −1.5 % | −0.7 % |

With decay on the weights only, the best decay is higher (0.6 to 1.0), and the model better than with decay on everything at its best.
Against the reference its 10-day loss is 5.6 % (0.6) and 6.1 % (1.0) lower.

**Learning rate at that decay** (0.6 on the weights only: **C**, one seed, against C):

| Peak learning rate | Validation loss | 10 days | After the filter | First day |
|---|---|---|---|---|
| 1e-3 | +2.2 % | +1.5 % | +1.5 % | +2.2 % |
| **2e-3 (C)** | 0.04563 | | | |
| 4e-3 | +9.1 % | +5.0 % | +4.9 % | +9.9 % |

2e-3 stays the best of the three. 4e-3 costs far more than with a decay of 0.1.

## Where the layers are normalized

A message passing step adds `LN(MLP(LN(x)))` to the state `x` of its nodes and edges, and normalizes the summed messages too (called Peri-LN by
[Kim et al. 2025](https://arxiv.org/abs/2502.02732), who compare the layouts in transformers); the output MLP of the
interpolating decoder sees the normalized state. Until 30 Dec 2026 only
the output of the MLPs was normalized, `x + LN(MLP(x))`, as in GraphCast and in all the runs above. The two other layouts, with the
settings of C (two seeds each, against the one of C):

| Layout | Validation loss | 10 days | After the filter | First day | Time of a step |
|---|---|---|---|---|---|
| Before the MLP, `x + MLP(LN(x))` | −1.2, −1.4 % | −1.0, −0.9 % | −0.8, −0.8 % | −1.4, −1.5 % | +2 % |
| **Before and after**, `x + LN(MLP(LN(x)))` | −2.0, −1.9 % | −1.3, −1.4 % | −1.2, −1.3 % | −2.1, −2.0 % | +13 % |

Neither gain is smoothing. The seeds of a layout differ by at most 0.2 % on either loss, and both runs that normalize before and after are
better than both that normalize only before (by 0.35–0.5 % over 10 days, 95 % intervals above zero). The times are
those with the messages summed by scatters; see CLAUDE.md, "Memory controls", for those with tables. In the layout of before the state grows
over the steps (its root mean square from 1.1 to 2.2 over 8 steps) and so do the inputs of the MLPs; normalized, they keep one size.
That this is the cause of the gain was not tested. Not measured at 0.25°, nor with the GNN decoder, whose steps have
the same layout and whose output MLP gets the state as it is, as in GraphCast.

## Longer runs

The weights remember an update for about 1 / (learning rate × decay) steps ([Wang and Aitchison 2024](https://arxiv.org/abs/2405.13698)):
10,000 at the peak of `production_run.toml`, 830 with 2e-3 and 0.6. The two published rules disagree on what a longer run needs:

- the decay falls with the square root of the number of steps ([Loshchilov and Hutter 2019](https://arxiv.org/abs/1711.05101), appendix
  B.1, from experiments they call not very comprehensive): 0.6 in 5,000 steps gives 0.2 in 40,000;
- the best memory, in epochs, stays the same (Wang and Aitchison, for larger datasets): 0.6 stays 0.6.

Runs of 20,000 steps are to tell them apart, before `production_run.toml` changes.
