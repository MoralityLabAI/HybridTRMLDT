# ISP-03: learned bounded loop readout

`readout.py` fits a small signed controller on stored recurrent states. It accepts
the existing `TRMProposer.forward(...).latents` interface, whose dimensions are
`batch, recurrence_step, latent`. The fitted mixture returns a latent that a
caller can pass through its original task head. NumPy handles the CPU training;
PyTorch stays optional.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30s python -m research_gym.isp03.run --output /tmp/isp03
python -m pytest tests/test_isp03.py
```

The CLI enforces 1 GiB of address space and 25 CPU seconds on Linux. A new output
directory receives all raw paired outcomes, train/evaluation traces, fitted small
controller weights, and a receipt. Nothing is downloaded. Actual LLM rollouts
belong to the operator's separately capped local Inky Mini runner.

## Coefficient constraint

For logits `z = W[standardized_features, 1]`, the controller sets

\[
a_k = B\,\frac{\tanh z_k}{1+\sum_j\sqrt{\tanh^2 z_j+10^{-8}}},\qquad
\widehat h=\sum_k a_k h_k.
\]

This guarantees `sum(abs(a)) < B`. Here `B=2`. The analytic gradient is checked
against finite differences. Feature means and scales come from training roots;
evaluation rejects overlapping source roots. Only a batch tagged `train` may
enter the optimizer. Tagging and provenance cannot establish that an external
source has remained sealed, so its operator must preserve that history.

For `h_k=T^k h_0` the mixture is `p(T)h_0`. Nonlinear TRM states receive the label
`state mixture`. Their recurrence generally has no single polynomial operator
interpretation. The existing native TRM trace begins after its first update;
the synthetic linear fixture includes its initial state. Callers should preserve
that index convention in their capture ledger.

## Fixed experiment

The public generator draws eight training roots and four evaluation roots, each
with 32 examples. Linear and nonlinear variants share their root draws. Context
features `(c,c²)` choose a bounded signed teacher mixture. The teacher is a known
structural ceiling and supplies the synthetic targets. The experiment measures
whether a small controller can fit this known law on new draws.

All optimizer settings are fixed before evaluation: 400 Adam steps, rate 0.04,
and L1 budget 2. Baselines include the last state, the mean, the fixed depth chosen
using training error, a fitted static mixture, a random controller, and the same
fit after shuffling training context features. Every arm is charged for the same
four stored states. The receipt gives each arm's parameter count and observed
coefficient norm; controller arithmetic is additional to recurrence work.

This is a synthetic pilot with four evaluation roots. It reports every arm and
every per-case squared error. The receipt contains the EvalMath evidence fields,
sets `development_only`, and keeps the two variants in the same root groups.
There is no claim about trained transformer reasoning, causal mediation, or
population generalization. No trained checkpoint was evaluated.

## Reuse on captured TRM states

```python
from research_gym.isp03.readout import Batch, fit, readout_trm_output

# output = trm.forward(features), under the existing external resource cap.
# Supply training targets in the same latent/readout space as the stored states.
batch = Batch(context_features, output.latents, training_targets,
              tuple(source_root_ids), "train")
controller, losses = fit(batch)
mixed = readout_trm_output(controller, context_features, output)
```

The adapter detaches tensors to CPU NumPy and fits only the readout. It does not
backpropagate into the recurrent model. BF16 tensors convert explicitly to CPU
float64, preserving their represented values. Each converted array is capped at
128 MiB and the complete converted batch at 256 MiB. The task head can be applied after
converting the returned array to the caller's tensor dtype and device. Regression
targets here must have the same dimension as a latent; for a linear task head,
capture each head-projected state and use task-space targets. A nonlinear task
head needs its own differentiable objective.

`tests/test_isp03_native.py` runs the repository's native eight-dimensional random
TRM in both FP32 and BF16. It checks that a one-hot state readout reproduces the
native action logits, then passes a fitted mixture through the unchanged action
head. CPU PyTorch 2.15.0+cpu passed these interface checks under a 1 GiB address-space
cap. This check loads no trained checkpoint and measures no reasoning uplift.

`export_batch` writes an exclusive pickle-free archive with features, states,
targets, root IDs, split and source provenance. `load_batch` validates the shape
contract and a 256 MiB bound. `save_controller` and `load_controller` preserve the
fitted controller and its training-root custody in a pickle-free archive bounded
to 1 MiB. Use external archives through:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30s python -m research_gym.isp03.run \
  --train development-train.npz --evaluation development-eval.npz --output /tmp/isp03-captured
```

The source inspiration is [the pinned invariant-subspace manuscript](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex).
ISP-01 uses an infinity-norm coefficient cap; this readout uses an L1 cap. Those
budgets must retain their names in any combined report.
