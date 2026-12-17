---
title: "Quest, Audited: the Min/Max 'Upper Bound' Sits 16σ Above Every Score, Still Beats Mean-Pooling, and Its 7.03× Is 88% of an Exact 8× Ceiling"
date: 2026-12-18
tags: [attention, kv-cache, sparse-attention, long-context, reproducibility]
excerpt: "Quest picks KV-cache pages for each decode step using an upper bound built from per-channel min/max keys. I checked the paper's memory arithmetic and simulated the bound. The 7.03× self-attention speedup at 32K tokens with a 2,048-token budget reaches 88% of an exact 8× memory ceiling. The §3.5 example only works if '4K pages' means 4K tokens, and the KV-size footnote multiplies out to 16 MiB. The two end-to-end figures together imply that 4-bit weights cut non-attention time by only 1.83×. The bound itself is vacuous: on isotropic keys it sits 15.9σ above the mean score and could prune 0 of 2,048 pages exactly. It still ranks pages better than mean-pooling, because what matters is how few channels carry the score: a needle reaches 90% recall at 10σ when the score is spread evenly over channels and at 5σ when it is concentrated, while mean-pooling needs 11–12σ either way. A randomized Hadamard rotation, as used in rotation-based KV quantization, takes part of that advantage away."
---

**Quest** (Tang, Zhao, Zhu, Xiao, Kasikci, Han; ICML 2024; [arXiv 2406.10774](https://arxiv.org/abs/2406.10774), [code](https://github.com/mit-han-lab/Quest)) keeps the whole KV cache in paged memory. For each page of `S` keys it stores two extra vectors: the per-channel minimum `m` and maximum `M`. At each decode step it scores every page with

```python
# Algorithm 1: page criticality
U = np.maximum(q * m, q * M).sum(-1)    # (num_pages,)
pages = np.argpartition(-U, K)[:K]      # top-K pages -> ordinary paged attention
```

`max(q_i·m_i, q_i·M_i)` is at least `q_i·k_i` for every key in the page, whatever the sign of `q_i`. So `U` is a true upper bound on the page's highest attention logit. The paper reports near-perfect passkey retrieval at about 1% token budgets, a 7.03× self-attention speedup over FlashInfer at 32K tokens, and 1.74× / 2.23× end-to-end decode speedups with FP16 / 4-bit weights.

I read the v2 PDF and simulated the selector in numpy (32,768 keys, `d = 128`, 2,048-token budget, 100–150 trials per cell). No GPU, so timings are untested; the ceilings are exact.

## 1. The memory arithmetic: right formula, broken example

§3.5 derives the fraction of the KV cache that Quest reads:

```
estimation: 2 vectors per page, K side only   -> 1/S
attention:  K pages of S tokens, K and V      -> K·S/L
fraction  = 1/S + K/PageNum
```

The formula is right. The worked example is not. It takes "16 KV pairs per page, context length 64K, and we choose the top 4K pages" and concludes 8×. But 64K/16 gives exactly 4,096 pages, so the top 4K pages are *all* of them, and the fraction becomes 1/16 + 1 = 1.0625. That is more traffic than dense attention. The 8× only comes out if "4K" means 4K *tokens*, i.e. 256 pages: 1/16 + 1/16 = 1/8.

The headline holds up. At 32K tokens with a 2,048-token budget, the ceiling is `1/(1/16 + 2048/32768) = 8.00×`, so the measured **7.03× is 88% of the ceiling**. The ceiling rises with page size, and this matters in §4:

| S | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| ceiling at L=32K, B=2048 | 5.33× | 8.00× | 10.67× | 12.80× |

Also, the KV-size footnote reads `2 ∗ 32 ∗ 32 ∗ 32 ∗ 128 ∗ 2 = 16GB`, but that product is 16 MiB. The sequence-length factor has to be 32,768 to get 16 GiB.

**The end-to-end numbers, through Amdahl.** If attention takes fraction `f` of decode time and gets 7.03× faster, then a 1.74× end-to-end speedup gives `f = (1 − 1/1.74)/(1 − 1/7.03) = 49.6%`. That is close to the paper's own "53% of the inference latency". The 2.23× figure with 4-bit weights gives `f = 64.3%`. Holding attention time fixed, the two figures together mean that 4-bit weights shrank everything *other than* attention by only **1.83×**, not the 4× that the weight bytes would suggest. If that part had shrunk the full 4×, the same 7.03× kernel would have produced 3.16× end-to-end. The rest of the decode step caps the end-to-end gain, not Quest.

## 2. The upper bound never bounds anything

Assume the channels are independent and `k_c ~ N(0, σ_c²)`. Then each page's bound is `U = Σ_c |q_c| σ_c · max₁₆(z)`. With `E[max of 16 normals] = 1.766`, measured in units of the score's own standard deviation `sd = ‖q∘σ‖₂`:

```
E[U] / sd  = 1.766 · ‖q∘σ‖₁ / ‖q∘σ‖₂      # 15.9 for isotropic keys at d=128
sd(U) / sd = 0.544                         # the sd of a max of 16 normals, for any σ
```

On isotropic keys every page's bound sits about **16σ above the mean score**. The largest real logit among 32K noise keys is about 4σ. I counted how many pages a branch-and-bound search could discard *exactly*, meaning pages with `U` below the true maximum logit. With a needle at 4–10σ that count was **0.000** in every isotropic trial. Even with a strongly concentrated spectrum it only reached 6–92%, and only for strong needles.

So Quest ranks pages by a statistic that happens to be an upper bound; the guarantee never comes into play. Whether the ranking works depends on how much a matching key raises its own page's `U` compared with the 0.544σ spread of `U` across pages.

## 3. Why it works anyway: the score's effective dimension

I planted one needle key `z` standard deviations above the score mean. It was shifted along the direction that raises `q·k` with the smallest change in Mahalanobis distance. I then asked whether its page lands in the top 128 of 2,048 pages, where chance is 6.25%. The channel spectrum was `σ_c² ∝ c^(−α)`, and I summarize it by the participation ratio `d_eff = (Σσ_c²)²/Σσ_c⁴`.

Smallest `z` that reaches ≥90% recall (S = 16, steps of 1σ):

| α | d_eff | Quest min/max | Mean-pool (MoBA-style) | Exact page max |
|---|---|---|---|---|
| 0 | 128 | 10σ | 11σ | 4σ |
| 0.5 | 82.8 | 9σ | 12σ | 5σ |
| 1.0 | 18.0 | 8σ | 12σ | 5σ |
| 1.5 | 4.9 | 6σ | 12σ | 4σ |
| 2.0 | 2.5 | 6σ | 12σ | 4σ |
| 3.0 | 1.4 | 5σ | 12σ | 5σ |

Mean-pooling depends only on `S`, not on the basis. The needle adds `z/S` to the pooled score, while the noise is `1/√S`, so the effective signal is `z/4`, and it needs 11–12σ regardless of the spectrum. (I derived that `√S` penalty in the [MoBA audit](/blog/moba-mixture-of-block-attention-mean-pool-gate-sqrt-b-causal-sparsity-audit).) Quest depends on the basis. When a few channels carry the score, the needle's coordinates in those channels go past the page's max, and `U` rises almost one-for-one with the logit. When the score is spread over 128 channels, each coordinate moves by only about `z/√128`, mostly stays inside the page's range, and Quest is barely better than mean-pooling. Real LLM keys have strong per-channel outliers (the reason per-channel key quantization works), which puts them toward the bottom of this table.

**A conflict the paper doesn't mention.** §3.5 calls Quest "compatible with existing quantization mechanisms". Rotation-based KV quantization (QuaRot-style Hadamard on K, or the random rotations in [TurboQuant](/blog/turboquant-random-rotation-lloyd-max-qjl-kv-cache-quantization)) leaves `q·k` unchanged but flattens the channel spectrum on purpose. Quest's statistic is not rotation-invariant. I applied a randomized Hadamard to `q` and `K` and left the logits identical:

| keys | z | recall, native basis | recall, Hadamard-rotated |
|---|---|---|---|
| α = 2 power law | 4σ | 0.63 | 0.53 |
| α = 2 power law | 6σ | 0.96 | 0.82 |
| 8 outlier channels at 8× | 4σ | 0.51 | 0.37 |
| 8 outlier channels at 8× | 6σ | 0.91 | 0.79 |

The bound also moves from 7–11σ to 17–20σ above the mean. The rotated channels stay correlated, so recall doesn't fall all the way to the isotropic level (0.45–0.50 at 6σ), but a quarter to a third of Quest's edge over the isotropic case is gone. If you rotate the KV cache, compute Quest's metadata *before* the rotation, or keep a separate unrotated min/max.

## 4. Page size: the ceiling goes up, recall goes down

At a fixed 2,048-token budget, larger pages make estimation cheaper (`1/S`) but leave fewer, coarser pages to choose from. Recall for Quest / mean-pool:

| keys | S | ceiling | z = 6 | z = 8 |
|---|---|---|---|---|
| isotropic | 16 | 8.00× | 0.50 / 0.44 | 0.82 / 0.67 |
| isotropic | 32 | 10.67× | 0.33 / 0.22 | 0.51 / 0.45 |
| isotropic | 64 | 12.80× | 0.15 / 0.25 | 0.33 / 0.33 |
| α = 2 | 16 | 8.00× | 0.96 / 0.47 | 1.00 / 0.67 |
| α = 2 | 32 | 10.67× | 0.94 / 0.27 | 0.99 / 0.45 |
| α = 2 | 64 | 12.80× | 0.87 / 0.21 | 0.99 / 0.27 |

On concentrated spectra, Quest moves to S = 64 with almost no loss and gains 1.6× of ceiling. Mean-pooling falls to near chance. On flat spectra both methods collapse past S = 16, so the paper's default is the sensible choice there. The right page size depends on each head's key spectrum, which you can measure offline.

## What to take away

- **7.03× is real and close to the limit.** The traffic ceiling `1/(1/S + B/L)` is the number to quote. Fix §3.5's "4K pages" to 4K tokens before reusing the example.
- **The bound is a ranking statistic, not a guarantee.** It sits 1.766·‖·‖₁/‖·‖₂ σ above the mean score, 16σ when isotropic, and it almost never allows exact pruning.
- **Quest's edge over mean-pooling is basis-dependent.** It is worth 5–7σ of needle strength at low `d_eff` and almost nothing at `d_eff ≈ 128`. Rotation-based KV quantization takes part of that edge away.
- **Measure `d_eff` per head before choosing S.** For concentrated heads, S = 64 keeps 87–99% recall and lifts the ceiling from 8× to 12.8×.
