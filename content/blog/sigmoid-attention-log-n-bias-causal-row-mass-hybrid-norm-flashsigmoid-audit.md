---
title: "Sigmoid Attention, Audited: b = −log n Normalizes Nothing Under a Causal Mask, Hybrid-Norm Does the Real Work, and the 1.25× LLM Speedup Is Out of FlashSigmoid's Reach"
date: 2026-12-12
tags: [attention, transformers, gpu-kernels, numerics, reproducibility]
excerpt: "Apple's sigmoid attention swaps the row softmax for an elementwise sigmoid with bias b = −log n, and it ships FlashSigmoid, a kernel 17% faster than FlashAttention-2. I checked the bias math, the reference kernel, and the speedup arithmetic, and trained small causal LMs. The bias gives row mass e^(s²/2), not 1. The shipped kernel takes one scalar bias, so under a causal mask row i sums to roughly i/n. With the paper's ALiBi, heads start at 0.0004–0.06 total mass. In training, fixing the key count per row recovers only 24% of the loss gap to softmax, while hybrid-norm recovers 65%, matching the paper's own table where the bias hurts once hybrid-norm is on. The 1.25× LLM step speedup was measured against JAX attention without FlashAttention. FlashSigmoid's own training kernel gain caps end-to-end speedup at 1.104× even if attention were the whole step. And the tanh-based sigmoid cancels catastrophically at exactly the operating point the bias selects."
---

**Sigmoid attention** (Ramapuram, Danieli, Dhekane, Weers, Busbridge, Ablin, Likhomanenko et al., Apple; [arXiv 2409.04431](https://arxiv.org/abs/2409.04431), ICLR 2025) replaces the row softmax with an elementwise `sigmoid(QKᵀ/√d + b)`. There is no row max, no row sum, and no online rescaling. The paper's recipe is a bias `b = −log n`, QK-norm, and LayerScale or hybrid-norm. With that recipe sigmoid matches softmax across vision, speech, and language, up to a 7B LLM. The paper also ships **FlashSigmoid**, a FlashAttention-2 fork that is 17.4% faster at inference on H100.

I read the v2 PDF and the [reference repo](https://github.com/apple/ml-sigmoid-attention) (CUDA kernel, training configs), checked the bias math numerically, trained small causal LMs, and redid the speedup arithmetic. I have no NVIDIA GPU, so kernel timings stay untested.

## What b = −log n actually buys

Appendix E motivates the bias like this. Pick `b` so that `Σⱼ sigmoid(zⱼ + b) ≈ 1`, mimicking softmax's normalization. If all logits are 0, `e^(−b) = n − 1` gives exactly that, hence `b ≈ −log n`. For small weights, `sigmoid(z − log n) ≈ e^z / n`, so the row mass is roughly the sample mean of `e^z`. The appendix itself models logits as `N(0, s²)`, and under that model the mass is `E[e^z] = e^(s²/2)`, not 1:

```python
import numpy as np
sig = lambda x: 1/(1+np.exp(-x)); n = 4096
for s in [0.5, 1, 2, 3]:
    z = np.random.default_rng(0).normal(0, s, (200, n))
    print(s, sig(z - np.log(n)).sum(1).mean(), np.exp(s*s/2))
```

| logit std s | row mass at b = −log n | e^(s²/2) | b that gives mass 1 |
|---|---|---|---|
| 0.5 | 1.13 | 1.13 | −8.43 |
| 1 | 1.65 | 1.65 | −8.86 |
| 2 | 6.94 | 7.39 | −10.2 |
| 3 | 38.1 | 90.0 (saturation caps it) | −12.8 |

The normalizing bias is `b* ≈ −log n − s²/2`. Not fatal, since QK-norm pins `s ≈ 1` at init and the appendix claims only "order-optimal", but row mass now grows as `e^(s²/2)` with the learned QK gains. Softmax has no such coupling.

## The causal mask breaks the premise

Softmax normalizes over the keys a row can actually see. FlashSigmoid takes a single `float sigmoid_bias`, and the repo's language-model configs set `sigmoid_bias: -7.62`, which is `−ln 2048`. So under a causal mask, row *i* sums over *i* keys with a bias tuned for *n*, and its mass is about `(i/n)·e^(s²/2)`. At n = 4096 and s = 1, the first token's row sums to 0.0004, position 410 to 0.15, and only the last row reaches 1.65. That is a 4096× spread in attention-output scale across positions, from one constant.

The paper's LLMs also use ALiBi, which multiplies each key's weight by `e^(−m·(i−j))`. A head with slope *m* effectively sees about `1/m` keys, so its mass is about `1/(n·m)` no matter where the row sits. With 32 heads and slopes `2^(−8k/32)` at n = 4096, zero-logit row masses at the last position run from **0.0004 (steepest head) to 0.063 (shallowest)**. In the configuration the paper trains, the bias normalizes no head to anything near 1.

## Does it cost anything? A small causal LM

Setup: 4 layers, d = 192, 6 heads, 256-character context, causal attention with ALiBi and QK-norm, as in the paper's LLM recipe. Each run is 1,500 AdamW steps at lr 3e-3, trained on this blog's own markdown, with two seeds per variant. The four variants are softmax; sigmoid with the shipped scalar `b = −log 256`; sigmoid with a per-row `bᵢ = −log(i+1)`, which fixes the visible-key count; and the scalar bias plus hybrid-norm. Loss is bucketed by position:

| variant | val loss | Δ pos 0–8 | Δ 8–32 | Δ 32–128 | Δ 128–256 | row mass, end (pos 0 / 255) |
|---|---|---|---|---|---|---|
| softmax | 1.486 | — | — | — | — | 1 / 1 |
| sigmoid, b = −log n | +0.066 | +0.015 | +0.046 | +0.066 | +0.072 | 0.019 / 0.19 |
| sigmoid, bᵢ = −log i | +0.050 | +0.008 | +0.051 | +0.049 | +0.053 | 0.30 / 0.24 |
| b = −log n + hybrid-norm | +0.023 | −0.017 | +0.017 | +0.025 | +0.025 | 0.007 / 0.11 |

Seed spread is 0.003–0.01, under every gap. I predicted that early positions would pay for their starved rows. They don't: the scalar-bias gap is smallest at positions 0–8 and grows with position. Fixing the per-row key count recovers only 24% of the gap, and training never restores mass 1 (position 0 still carries 10× less than position 255). Hybrid-norm recovers 65% while pushing raw mass even lower, because a normalized output makes the mass irrelevant. What matters is that something fixes the output scale, and the bias doesn't. One LR and a tiny model: direction, not magnitude. Sigmoid's p99 gradient norm ran 0.51–0.63 against softmax's 0.47, echoing the paper's Fig. 26.

## Hybrid-norm is the normalizer

Hybrid-norm is `x + RMSNorm(Attn(x))`, a non-affine normalization of the attention output before the residual add. It cancels any per-token output scale, including the `i/n` and `1/(n·m)` factors above. The paper's own Table 11 points the same way. With hybrid-norm at 2K context, sigmoid **without** the bias averages 49.4 and sigmoid **with** it averages 48.7. Once something normalizes the output, the bias stops helping. The 4K and 7B runs that match softmax all use hybrid-norm. The same table also gives softmax hybrid-norm at 2K: 50.9, which beats every sigmoid row. The pre-norm 4K run with `b = −log n` alone trails by a point (48.2 vs 49.2).

## The speedups don't share a baseline

On H100, FlashSigmoid cuts forward time by 17.39% (18.76% causal) and forward+backward by 6.53% (9.46% causal) against FlashAttention-2, averaged over 64–78k tokens. The kernel computes `fmaf(0.5, tanh.approx(x), 0.5)`, which is one `MUFU.TANH` per score, the same SFU cost as softmax's single `exp2`. The gain comes from dropping the max/sum bookkeeping and the accumulator rescale, not from cheaper math.

The LLM step times in Table 3 are another matter. They show 1.12× (1B, 2K), **1.25×** (1B, 4K), and 1.13× (7B, 4K), but the text says those models were trained "in JAX without FlashAttention". Amdahl puts a hard ceiling on the FlashSigmoid route. A 9.46% cut in causal training kernel time yields at most `1/(1 − 0.0946) = 1.104×`, and only if attention were 100% of the step. The attention matmuls are `2nd` FLOPs per token per layer against `24d²` for the projections and MLP. That is 14% of FLOPs for the 1B model at 4K and 7.7% for the 7B. So a fused-kernel stack should expect roughly 1.01–1.03× end to end, and the paper's own ViT measurement (about 4% in training) fits. The 1.25× is real, but it measures sigmoid against unfused JAX softmax, not against FlashAttention.

## The tanh trick fails exactly where the bias puts it

`0.5 + 0.5·tanh(x/2)` cancels for very negative *x*: tanh is near −1, and adding 1 discards its leading bits. The bias puts every score there. At n = 2048 a zero logit becomes `sigmoid(−7.62) = 4.9×10⁻⁴`. The [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) only promises `tanh.approx.f32` a maximum relative error of 2⁻¹¹. Near −1 that is an absolute error of 4.9×10⁻⁴, which after the 0.5 scale bounds the error on σ at 2.4×10⁻⁴. That is half the value at n = 2048 and all of it at 4096. In a [forum post](https://forums.developer.nvidia.com/t/266206) that the kernel source credits, Norbert Juffa measures 67 ulps worst case in the positive half-plane and warns that the negative half-plane "suffers from subtractive cancellation". If the hardware's absolute error is symmetric (my assumption, not measured), it is about 4×10⁻⁶ on σ:

| n | logit z | σ(z − log n) | PTX-bound rel. error | inferred rel. error | BF16 cast of P |
|---|---|---|---|---|---|
| 2048 | 0 | 4.9e-4 | 50% | 0.8% | 0.2% |
| 2048 | −2 | 6.6e-5 | 369% | 6.2% | 0.2% |
| 4096 | 0 | 2.4e-4 | 100% | 1.7% | 0.2% |
| 4096 | −4 | 4.5e-6 | 5460% | 91% | 0.2% |

For the weights that carry the mass, the inferred error is 4–8× the BF16 rounding P already takes. For the long tail, the error is as large as the weights themselves. The classic `rcp(1 + ex2(−x))` route costs a second MUFU op but stays within 30 ulps in the negative half-plane.

## What I'd ship

- Treat the bias as a temperature prior, not a normalizer. If you want mass near 1, use `b = −log(visible keys) − s²/2`. Better still, use hybrid-norm and drop the fixed bias, as Table 11 suggests.
- Budget at most a 1.1× speedup on the attention kernel in training, not 1.25× end to end.
- Before trusting `tanh.approx` at n ≥ 4096, measure it against fp64 over z ∈ [−6, 2] − log n on your GPU.
