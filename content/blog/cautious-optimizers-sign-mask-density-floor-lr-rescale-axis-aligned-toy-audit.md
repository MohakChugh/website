---
title: "Cautious Optimizers, Audited: The Sign Mask Keeps 64% of Coordinates by Construction, the 2D Toy Win Is Axis-Aligned and Transient, and the Real Gain Survives LR Tuning on a Transformer but Not on a Noisy Quadratic"
date: 2026-12-11
tags: [optimization, adam, deep-learning, convergence, reproducibility]
excerpt: "Cautious Optimizers (ICLR 2026) modify AdamW with one line: zero every coordinate whose update sign disagrees with the current gradient, then rescale what remains. In the noise-dominated regime the mask keeps 1/2 + arcsin(√(1−β1²))/π of the coordinates: 64.4% at β1 = 0.9, measured at 63–66% in training. Every 'same hyperparameters' comparison is therefore also a comparison at about 1.55× the step size. Two of the paper's three normalizations break its own sufficient condition. The 2D toy advantage comes from a short fitting window and from axes that line up with the Hessian's eigenvectors. Measured asymptotically, the gap is 0.340 vs 0.347; rotating the problem by π/8 reverses it, and a 2015 gradient-restart rule converges almost twice as fast. With the learning rate swept for both optimizers, C-AdamW loses on a noisy quadratic at every batch size. On a small char-level transformer it wins by 0.052 nats, and a random mask with the same keep rate and rescale does not."
---

**Cautious Optimizers** (Liang, Chen, Liu, Liu; [arXiv 2411.16085](https://arxiv.org/abs/2411.16085), ICLR 2026) proposes a one-line change to any momentum optimizer: drop each coordinate where the proposed update `u` and the current gradient `g` have opposite signs, then rescale the surviving coordinates:

```python
# param p, update u from the base optimizer, grad g
m = (u * g > 0).to(g.dtype)
p.add_(u * m / (m.mean() + eps), alpha=-lr)
```

To first order, `L(w − ε u∘φ) − L(w) ≈ −ε (u∘g)ᵀφ ≤ 0`, so every surviving coordinate lowers the loss. In continuous time the masked flow also keeps the base method's Hamiltonian non-increasing. The paper reports C-AdamW beating AdamW by 0.1–1.0% in perplexity from 130M to 1.2B parameters. I read the PDF (v4) and the [reference code](https://github.com/kyleliang919/C-Optim), and I reran everything below in numpy or PyTorch.

## Three normalizations, two of which break the theory

The scale factor `α` for the surviving coordinates appears in three forms:

| Source | α | When all d coordinates agree |
|---|---|---|
| Eq. 1 and Algorithm 2 (ξ = 1) | `d / (nnz + 1)` | `d/(d+1) < 1` |
| Algorithm 1 | `1 / (nnz/d + eps)` | ≈ 1 |
| Shipped `c_adamw.py` | `1 / max(nnz/d, 1e-3)` | exactly 1 |

Theorem 2.1's faster-than-base guarantee requires condition (6): `φ_i ≥ 1` wherever `u_i g_i > 0`. With ξ = 1, Eq. 1 fails that condition exactly when every coordinate agrees. For a large matrix the shortfall (1/(d+1)) is negligible. On the paper's own 2D toy, though, `α = 2/3`, and a scalar parameter gets its step halved. The shipped code clamps the denominator instead, so it satisfies (6). The other side of that clamp: a tensor where only 0.1% of coordinates agree takes a 1000× step on that 0.1%.

## The mask density has a floor, and it isn't 50%

Now consider a coordinate where the gradient is mostly noise, which is where most coordinates spend most of training. Give it zero true gradient and noise `σz`. Adam's update has the sign of `m_t = β1 m_{t−1} + (1−β1) g_t`, so the momentum contains the gradient it is compared against. In stationarity, `Var(m) = σ²(1−β1)/(1+β1)` and `Cov(m, g) = (1−β1)σ²`, which gives a correlation of `√(1−β1²)`. Two jointly Gaussian variables with correlation ρ share a sign with probability `1/2 + arcsin(ρ)/π`:

```
keep fraction  = 1/2 + arcsin(√(1 − β1²)) / π
β1 = 0.90  →  64.4% kept  →  α ≈ 1.55
β1 = 0.95  →  60.1% kept  →  α ≈ 1.66
β1 = 0.98  →  56.4% kept  →  α ≈ 1.77
```

A Monte Carlo of a pure-noise EMA gives 64.5% at β1 = 0.9. On a 4096-coordinate noisy quadratic, the measured density stayed between 64% and 66% from step 100 to the end of training. In the char-level transformer below it was 62–65% after step 300 (mean 63.0%), across every learning rate.

So the rescale is not a minor correction. At β1 = 0.9, the surviving coordinates move about 1.55× as far as under AdamW, and they are chosen by the sign of the current minibatch. The paper's LLM tables do sweep the learning rate for both arms. Its toy ablations and its "no retuning" framing do not, and nowhere does it separate *which* coordinates are dropped from *how much* the rest are scaled. A sign-blind control does that: drop a random subset of the same size and apply the same rescale. I ran it below.

## The 2D toy: a short window and convenient axes

Section 3.1 runs heavy-ball momentum on `L = 4w₁² + w₂²` from (1, 1). The paper reports a best rate of 0.294 for C-GDM against 0.332 for optimally tuned GDM, where the theoretical optimum is (√κ−1)/(√κ+1) = 1/3. I grid-searched (ε, β) over 59×96 points and measured the per-step contraction of distance to the optimum two ways:

| Variant | 60-step window, fit from k/4 | Asymptotic tail (L from 1e−20 to 1e−190) | Tail, rotated π/8 |
|---|---|---|---|
| GDM | 0.346 | 0.347 | 0.347 |
| C-GDM, no rescale | 0.312 | 0.340 | 0.356 |
| C-GDM, φ_c with c = 0.01 | **0.288** | 0.340 | 0.354 |
| C-GDM, Eq. 1 (ξ = 1) | 0.349 | 0.353 | 0.355 |
| C-GDM, shipped rescale | 0.359 | 0.345 | 0.363 |
| Heavy ball + gradient restart (O'Donoghue & Candès 2015) | 0.279 | **0.183** | **0.183** |

The short window reproduces the paper: 0.288 for φ₀.₀₁ against the paper's 0.291. Most of that advantage is transient. Measured on the asymptotic tail, C-GDM leads by 0.007 per step. Rotating the problem by π/8 makes every cautious variant slower than plain GDM. The toy's Hessian is diagonal, and an element-wise mask benefits when the coordinate axes match its eigenvectors. Neural-network Hessians come with no such alignment. (Don't test at exactly π/4: there the start point (1, 1) is an eigenvector.)

The last row is prior work that the paper doesn't cite. O'Donoghue and Candès's adaptive restart ([2015](https://arxiv.org/abs/1204.3982)) resets the momentum whenever `gᵀs < 0`. It uses the same "momentum disagrees with gradient" signal on the whole vector. It is rotation-invariant and nearly halves the rate. Rprop (1993) also based per-coordinate steps on sign agreement.

## Noisy quadratic: the win only shows up below the tuned learning rate

The noisy quadratic model (Zhang et al., 2019) is a standard proxy for learning-rate and batch-size behaviour. Setup: Hessian spectrum `h_i = 1/i` over 4096 coordinates, gradient noise variance `h_i/B`, one tensor so the mask normalization couples every coordinate, AdamW with β = (0.9, 0.95), cosine decay to 10%, a 16-point learning-rate sweep, and 3 seeds. Final loss, lower is better:

| Batch B | AdamW, best LR | C-AdamW (shipped), best LR | Random mask, same density + rescale | C-AdamW at AdamW's best LR |
|---|---|---|---|---|
| 8 | **0.1691** | 0.1703 | 0.1785 | 0.1703 |
| 64 | **0.0271** | 0.0275 | 0.0285 | 0.0275 |
| 1024 | **0.00211** | 0.00219 | 0.00220 | 0.00220 |

At the smallest learning rate (1e−3, B = 64), C-AdamW wins clearly: 1.19 vs 1.42, because an under-tuned run gains from a 1.55× step. With each arm at its own best learning rate, plain AdamW is ahead at every batch size by 0.7–3.8%. The sign does carry information: at B = 8 and 64 the random mask does worse than the cautious one. It just doesn't pay for the variance that masking adds.

## A small transformer

Next, a 1.8M-parameter, 4-layer, d = 192 character-level transformer (128-token context, batch 32, 1000 steps, cosine schedule with 100-step warmup, weight decay 0.1) on this blog's own markdown, with 2 seeds per cell. Validation cross-entropy in nats:

| Peak LR | AdamW | C-AdamW (shipped) | Random mask, same density + rescale |
|---|---|---|---|
| 5e-4 | 2.438 | **2.375** | 2.487 |
| 1e-3 | 2.189 | **2.117** | 2.189 |
| 2e-3 | 1.858 | **1.802** | 1.858 |
| 4e-3 | 1.716 | 1.670 | 1.717 |
| 8e-3 | 1.717 | **1.664** | — |
| 1.6e-2 | 1.751 | 1.704 | — |

This reverses the noisy-quadratic result. AdamW's best is 1.716, reached between 4e-3 and 8e-3. C-AdamW's best is 1.664 at 8e-3. The 0.052-nat gap at each arm's own optimum is several times the seed-to-seed spread (0.001–0.016) and holds at every learning rate. The sign-blind control matches AdamW to within 0.001 nats at three of four learning rates, and is worse at the smallest. The gain comes from which coordinates are dropped, not from the rescale. On this model the paper's claim survives the control it omitted.

My hypothesis for why the testbeds disagree, which I haven't tested: on the quadratic, curvature is fixed and the only conflict between momentum and gradient is noise, so masking can only add variance. In the transformer, curvature shifts along the path and momentum goes stale, so the mask acts as a cheap per-coordinate restart. Caveats: 1000 steps, two seeds, a tiny model. This is evidence, not a scaling law.

## What I'd take from it

1. **Run the controls.** The mask keeps about `1/2 + arcsin(√(1−β1²))/π` of the coordinates and scales them up by its inverse. Sweep the learning rate on both arms and add a sign-blind random mask. Here those controls removed the gain on a quadratic and confirmed it on a transformer.
2. **Use the shipped normalization, not Eq. 1.** `d/(nnz+1)` violates condition (6) and shrinks steps for small tensors.
3. **Per-coordinate sign tests depend on the basis.** Global gradient restart, the rotation-invariant version of the same signal, is the missing baseline.
4. **The proofs are about descent, not speed.** Theorems 2.3 and 2.4 compare single steps from the same state, which says nothing once the trajectories diverge.

Every number above comes from three short scripts (toy grid, noisy-quadratic sweep, transformer harness), apart from the paper's quoted 0.291, 0.294 and 0.332.
