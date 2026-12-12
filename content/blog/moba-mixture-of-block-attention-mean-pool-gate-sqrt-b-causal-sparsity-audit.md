---
title: "MoBA, Audited: a Mean-Pooled Gate Needs L·m ≥ √B, the Stated Sparsity Ignores the Causal Triangle, and 16× Beats Its Own FLOP Ceiling"
date: 2026-12-13
tags: [attention, sparse-attention, long-context, transformers, reproducibility]
excerpt: "Moonshot's MoBA routes each query to its top-k key blocks by scoring the query against each block's mean key. I checked the sparsity arithmetic, derived and simulated the gate's recall, and read the reference code. The quoted 81.25% and 95.31% sparsities divide by N, not by causal attention's N/2, so the real figures are 71.1% and 91.2–92.3%. The paper also calls the 8K setting both 81.25% and 75% sparse in one paragraph. Mean pooling shrinks a needle's z-score by √B: a token that stands out by 5σ selects its block 5% of the time at B=512, about chance. The block is found only when L·m/√B ≳ 3, which explains the fine-granularity ablation without the MoE analogy. Because the gate pools post-RoPE keys, a shared key mean of only 25% of the noise norm cuts recall from 98% to 22%. And the 16× speedup at 10M tokens exceeds the 13.0× causal-FLOP ceiling."
---

**MoBA** (Mixture of Block Attention; Lu, Jiang, Liu, Du et al., Moonshot AI with Tsinghua and Zhejiang; [arXiv 2502.13189](https://arxiv.org/abs/2502.13189), [code](https://github.com/MoonshotAI/MoBA)) treats key/value blocks as MoE experts. The context is split into blocks of size `B`. Each query scores every past block with `s_i = ⟨q, mean_pool(K[I_i])⟩` (Eq. 6), keeps the top-k, and runs FlashAttention over the union. The current block is always selected and causally masked, and it uses up one of the k slots (footnote 3, and `moba_topk - 1` in `moba_efficient.py`). The gate is parameter-free, so layers can switch between MoBA and full attention. The paper reports matching scaling laws, 0.7818 vs 0.7849 on RULER@128K, and 6.5× / 16× attention speedups at 1M / 10M tokens. The authors say MoBA is already deployed to serve Kimi's long-context requests.

I read the v1 PDF and the reference code and simulated the gate in numpy. I have no GPU, so timings are untested; the FLOP ceilings are exact.

## 1. "Sparsity up to" divides by the wrong denominator

The paper quotes sparsity as `1 − B·k/N`, as if every query saw all `N` keys. A causal query at position t sees t, and causal FlashAttention skips masked tiles, doing about N²/2 work. A MoBA query in block j attends `min(j, k−1)` full history blocks plus a causal triangle of its own block:

```python
def causal(N, B, k):
    n = N // B
    moba = sum(min(j, k-1)*B*B + B*(B+1)/2 for j in range(n))
    full = N*(N+1)/2
    return 1 - moba/full, full/moba   # true sparsity, attention-FLOP ceiling
```

| Setting (paper) | Stated | Causal-average | FLOP ceiling |
|---|---|---|---|
| 8K, B=512, k=3 (scaling laws) | 81.25% | **71.09%** | 3.46× |
| 32K, B=512, k=3 (trailing loss) | 95.31% | **92.33%** | 13.04× |
| 32K, B=2048, k=3 (hybrid runs) | 81.25% | 71.09% | 3.46× |
| 1M, B=4096, k=12 (Llama-8B-1M) | 95.31% | **91.22%** | 11.39× |
| 64 blocks, k=3 (10M scaling) | 95.31% | 92.33% | 13.04× |
| 32K, 8 blocks / select 2 | 75.00% | 65.62% | 2.91× |
| 32K, 128 blocks / select 32 | 75.00% | 56.83% | 2.32× |

So parity at "81.25% sparsity" is parity at 71%. The paper also contradicts itself: the paragraph that derives 81.25% for the 8K runs ends with "despite its sparse attention pattern with sparsity up to 75%." And the granularity ablation (Fig. 4) does not hold compute fixed: every row is "75%," but true sparsity falls from 65.6% to 56.8%, so finer settings attend to ~25% more keys. The conclusion still holds, for a reason shown below.

The speedups: 6.5× at 1M is 57% of the 11.39× ceiling, plausible after gating and varlen overheads. At 10M (64 blocks, top-3) the paper reports **16×** against a causal-FLOP ceiling of **13.04×**, and the gate's own `N·n·d` cost only lowers it. So the baseline did more than causal work (perhaps not skipping masked tiles under the head-sharded tensor-parallel setup) or something besides FLOPs was timed. Against non-causal attention the ceiling would be 26×; the report doesn't say.

## 2. Mean pooling divides the signal by B and the noise by √B

Simplest model: i.i.d. keys, plus a "needle" of L tokens in one block whose logit exceeds a typical key's by `m` standard deviations. A block's gate score is the mean of B logits, so its noise standard deviation is `σ/√B` and the needle adds `L·m·σ/B`. Measured in units of block-score noise, the needle block sits at

```
δ = L·m / √B
```

A historical block is selected if it ranks in the top `k−1` of `n−1` competitors:

```python
def recall(delta, nh, slots):   # needle ~ N(δ,1), others ~ N(0,1)
    xs = np.linspace(-8, 8+delta, 4001); p = 1 - norm.cdf(xs)
    tail = sum(comb(nh-1, r) * p**r * (1-p)**(nh-1-r) for r in range(slots))
    return (norm.pdf(xs - delta) * tail).sum() * (xs[1] - xs[0])
```

Monte Carlo with d=128 matches the closed form. The setting is 32K tokens, B=512, 63 history blocks, and 2 slots:

| Needle | δ | Closed form | Simulated | Oracle (block max-logit) |
|---|---|---|---|---|
| 1 token, m=5 | 0.22 | 0.050 | 0.052 | 0.845 |
| 1 token, m=8 | 0.35 | 0.065 | 0.070 | 1.000 |
| 8 tokens, m=5 | 1.77 | 0.432 | 0.400 | 1.000 |
| 32 tokens, m=3 | 4.24 | 0.985 | 0.988 | 0.998 |

Chance is 2/63 = 0.032. A single token that full attention would pick out at 8σ is essentially invisible to the gate, because 8/√512 = 0.35. The gate does not find individual keys. It detects semantic density: a block wins when roughly `L·m ≥ 3√B`. At B=512 that means about 70 "σ-tokens," for example 25 tokens each 3σ hot. At B=4096 (the 1M model) it means about 190. That fits MoBA passing needle-in-a-haystack, since a needle sentence is dozens of correlated tokens. It also predicts the failure mode: relevance concentrated in one or two tokens (an ID, a number, a variable name) routes at near-chance unless the model learned to smear it over neighbouring keys, and hard top-k passes no gradient to the scores to teach that.

The √B law also explains Fig. 4 mechanically, with no appeal to "fine-grained experts." I held the paper's nominal 75% fixed (select n/4 of n blocks) and used a 32-token, m=3 needle:

| Blocks | B | δ | Chance | Recall |
|---|---|---|---|---|
| 8 | 4096 | 1.50 | 0.143 | 0.650 |
| 16 | 2048 | 2.12 | 0.200 | 0.893 |
| 32 | 1024 | 3.00 | 0.226 | 0.977 |
| 64 | 512 | 4.24 | 0.238 | 1.000 |

Smaller blocks raise δ as 1/√B; recall saturates by 64 blocks (128 also gives 1.000), matching the paper's finding that the gap separates the coarsest setting from the rest. Splitting the same needle across a block boundary barely matters (0.998 vs 1.000), because either half can win even though each half carries only δ/2.

## 3. The gate pools post-RoPE keys

`moba_layer` is registered as a Hugging Face attention function, so it receives `query` and `key` after rotary embedding, and `key_gate_weight = k.mean(dim=1)` pools rotated keys. Rotation preserves isotropic noise, but real keys are not zero-mean: outlier channels are why KIVI quantizes keys per channel. Under RoPE, a constant pre-rotation mean `μ` becomes a rotating vector. Pooling over B positions removes it from the high-frequency pairs but leaves a deterministic, block-index-dependent term `⟨q, mean_t R(t)μ⟩` in the low-frequency pairs. That term does not shrink with √B, so it competes directly with δ.

Same setup (B=512, 63 history blocks, 2 slots, the 32-token m=3 needle that scores 98% on i.i.d. keys), now adding μ with `‖μ‖ = r·‖noise‖`:

| ‖μ‖ / ‖noise‖ | base 10⁴ | base 5·10⁵ |
|---|---|---|
| 0 | 0.980 | 0.980 |
| 0.25 | 0.227 | 0.213 |
| 0.50 | 0.080 | 0.120 |
| 1.00 | 0.073 | 0.067 |

A key mean a quarter the noise norm cuts recall to ~22%, and a larger base doesn't help. I can't measure μ in a trained MoBA model, and nothing explicitly pushes it down, since the gate passes no gradient. If you build such a gate, pool keys centred before rotation, `mean_t R(t)(k_t − μ̂)`, or gate on pre-RoPE keys. Subtracting the mean block score does nothing, as ranking is unchanged. Centring trivially restores 98% in my model; whether it matters at scale is untested.

## What holds up

The engineering: routing becomes two varlen FlashAttention calls plus a small `n × N` gate GEMM. The hybrid recipe (last 3 of 32 layers dense in the 1M model) is the right fix for everything above, since a dense layer finds the single-token needles the gate cannot. And scaling-law parity holds, read as 71% true sparsity at 8K.

## Takeaways

1. Report sparsity against causal attention; `1 − B·k/N` overstates it by 3–10 points here and 18 in the ablation.
2. Size blocks so `L·m ≥ 3√B` for the sparsest signal you must retrieve.
3. Check pooled keys for a shared mean, especially after RoPE.
4. A speedup above the causal FLOP ceiling is measuring the baseline.
