# A training curriculum in one run: a sketch

Not implemented. What it builds on is: training on a fixed number of autoregressive steps (`autoregressive_steps`), 10-day
rollouts during validation (`[validation.rollout]`) and the choice of the final model by them (`best_metric`). The changes
to the settings and the loop below were tried in a prototype (24 Dec 2026), on a tiny model on CPU; the launcher was not.

## GraphCast's schedule

[Lam et al. (2022)](https://arxiv.org/abs/2212.12794), supplement, section 4.5:

| Phase | Updates | Autoregressive steps | Learning rate |
|---|---|---|---|
| 1 | 1,000 | 1 | 0 to 1e-3, linear |
| 2 | 299,000 | 1 | down to 0, half cosine |
| 3 | 11,000 | 2 to 12, one more every 1,000 updates | 3e-7 |

The gradient goes through all the steps, each of them recomputed in the backward pass, as `autoregressive_steps` does.

## Settings

The number of steps becomes a function of the training step, written as a rule instead of a list of phases:

```toml
training_steps = 40_250
# One step until first_step, then 2, and one more every `every` training steps, up to `up_to`.
autoregressive_steps = { first_step = 39_000, every = 125, up_to = 11 }

[checkpoints]
best_metric = "rollout_loss"
```

A number stays valid. The learning rate needs nothing new: `warmup_cosine_decay_schedule` stays at `end_value` (3e-7 in
our settings) after `decay_steps`, so `first_step = decay_steps` gives GraphCast's three phases.

## The loop

The phase is computed from the training step, never stored, so that a resumed run cannot disagree with its checkpoint:

```python
for current_step in range(start_step, training_steps):
  if configs.autoregressive_steps_at(current_step) != steps:
    steps = configs.autoregressive_steps_at(current_step)
    train_iterator.close()  # stops the Grain workers
    train_stream = open_stream(steps)  # windows of steps + 1 days, another seed
    train_iterator = iter(train_stream.dataset)
    compiled_train_step = None  # compiled again for the new shapes
  ...
```

- **Parameters and optimizer state** carry over: the parameters do not depend on the number of steps.
- **Data:** each phase reads windows of its own length. Always reading the longest would keep one iterator, but read 6 times
  the data during the phase that is 97 % of the training.
- **Resuming:** the iterator is restored only if the checkpoint and the next step are in the same phase; after the last step
  of a phase the next one starts its own.
- **Prototype:** 5 training steps with 1, 1, 2, 3 and 3 autoregressive steps, whole, or stopped and resumed after step 2, 3 or 4
  (before a change, between two, within a phase): the same validation losses at every step.

## Without supervision

What would otherwise need somebody watching, in order of importance:

1. **The final model must be chosen by its rollouts.** With `best_metric = "valid_loss"` it is the checkpoint with the best
   one-step loss, likely one from before the last phase: the curriculum would run, and be thrown away without an error. The
   settings should refuse a curriculum with `valid_loss`.
2. **Running out of memory at the last phase**, after hours. Before the first step, the longest phase is compiled too (from
   shapes alone) and its memory logged, so that XLA's plan is known at the start. On an A100 at 1° 12 steps take 2 GiB more than one;
   the windows in host memory, 13 days instead of 2 for each one buffered, are the larger risk at 0.25°.
3. **Time limits.** At the limit a run saves and exits with status 75. The launcher would then put its own job back in the
   queue (`scontrol requeue`), and add `--continue` when `SLURM_RESTART_COUNT` is above 0. It must stop if the latest
   checkpoint has not advanced since the last start, and after a set number of restarts. To check on each cluster: whether
   jobs may requeue themselves. Otherwise the launcher submits its successor.
4. **Divergence.** Stop at a loss that is not finite. Rollouts that diverge rank last (done), so a bad phase costs time, not
   the model.

## Cost

A training step on k steps takes about 1.2 k times one on a single step (measured for k = 2, 4 and 12). In one-step updates,
with `every` = 1,000:

| `up_to` | Cost of the last phase | Beside GraphCast's 300,000 updates | Beside our 40,000 |
|---|---|---|---|
| 12 | 92,000 | +31 % | +231 % |

GraphCast's numbers cannot be copied: the last phase would cost twice the rest of the training. Keeping its share of the
updates (3.5 %) means `every` = 125: with `up_to` = 11 about 9,800 one-step updates, +24 %.

## To decide

- **How far:** GraphCast's 12 steps are 3 days, ours 12. The longer the horizon, the smoother the forecasts trained on the mean
  squared error; 4 to 6 steps may do better for the first days. The rollouts, by step and variable, show it.
- **The learning rate of the last phase:** 3e-7 was chosen for 11,000 updates; with 1,250 it may be too low to change
  anything. The cheapest first experiment is at 1°: from one trained model, a few hundred updates at 3e-7, 3e-6 and 3e-5.
