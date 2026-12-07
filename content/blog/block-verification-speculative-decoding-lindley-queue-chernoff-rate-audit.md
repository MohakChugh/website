---
title: "Block Verification for Speculative Decoding, Audited: Lossless to 1e-16, the Appendix Code Never Accepts a Full Draft, and the Speedup Is a Queue Whose Decay Rate Is the Chernoff Coefficient"
date: 2026-12-08
tags: [speculative-decoding, llm-inference, probability, queueing-theory]
excerpt: "Block verification (ICLR 2025) verifies a speculative draft jointly and is provably optimal among lossless verifiers. Exact enumeration confirms it is lossless to 2e-16. The appendix code, as printed, loops γ times instead of γ+1, never accepts the full draft (0.25–0.38 TV from the target), and NaNs when the two models agree. Underneath is a structure the paper does not mention: the acceptance weight is a Lindley queue, so deep-draft acceptance decays at the Chernoff coefficient, not 1 − TV (0.9431 fitted vs 0.9428 predicted). At the paper's own token-verification curve, the γ = 8 gain can be anywhere from 0.1% to 23%."
---

Speculative decoding checks drafted tokens one at a time. Token *i* is accepted with probability min(1, r_i), where r_i = M_b(X_i)/M_s(X_i) is the target-to-drafter ratio. The first rejection ends the block, and a correction token is drawn from the residual max(M_b − M_s, 0). Sun, Mendlovic, Leviathan, Aharoni, Ro, Beirami and Suresh ([arXiv 2403.10444](https://arxiv.org/abs/2403.10444), ICLR 2025) show this rule is not optimal. Their **block verification** looks at the whole draft jointly. They prove it lossless (Theorem 1) and optimal in expected tokens per iteration among *all* valid verifiers (Theorem 2). They report +8.3% block efficiency and +6.5% wall-clock with PaLM-2 at γ = 8.

I re-implemented Algorithm 2 and tested the lossless guarantee, the appendix code, and what sets the size of the gain.

## The algorithm in four lines

Block verification carries one scalar along the draft:

```
p_0 = 1
p_i = min(1, p_{i-1} · r_i)                      # weight for "keep sub-block X^i"
h_i = R_i / (R_i + 1 − p_i),  R_i = Σ_x max(p_i·M_b(x|X^i) − M_s(x|X^i), 0)
h_γ = p_γ
```

Draw η_i ~ U(0,1) at *every* position with no early exit, and set τ = the **largest** i with η_i ≤ h_i. The correction token comes from the residual at τ, with M_b scaled by p_τ. Unrolled:

```
token:  P(keep X^i) ∝ min(1,r_1) · min(1,r_2) ··· min(1,r_i)
block:  p_i = min over k ≤ i of  r_{k+1} · r_{k+2} ··· r_i     (empty product = 1)
```

Token verification caps every ratio at 1. Block verification caps only the running product, so a later token the target likes *more* than the drafter (r > 1) pays back an earlier r < 1. By the paper's Lemma 3, sub-block X^i survives with probability M_s(X^i)·p_i, so E[τ] = Σ_i E_{X~M_s}[p_i].

## Check 1: lossless, exactly

I used random prefix-dependent models (vocabulary 3, γ = 3), enumerated every draft and every τ, and ran the outer loop to 5 tokens:

| verifier | TV distance to target, first 5 tokens (3 seeds) |
|---|---|
| token verification | 2.5e-16, 2.7e-16, 2.5e-16 |
| block verification (Algorithm 2) | 2.0e-16, 2.2e-16, 2.3e-16 |
| appendix Python sketch, as printed | **0.383, 0.273, 0.250** |

Theorem 1 holds to machine precision. The paper's toy (M_b = (1/3, 2/3), M_s = (2/3, 1/3), γ = 2) reproduces exactly: 10/9 accepted tokens for token verification, 11/9 for block.

## Check 2: the appendix code is not the algorithm

Appendix A's sketch is labelled "for illustration purposes only." People will copy it anyway, and it has three problems.

1. **It does not run.** It loops over `xs` (the parameter is `drafts`), never allocates `sampling_weights`, and `qs.resize` fails with `cannot resize this array: it does not own its data` on views.
2. **It never accepts the whole draft.** It loops over the γ draft tokens, so step i = γ (keep X^γ with probability p_γ, then sample a bonus token) never runs. With the names fixed, 20,000 random γ = 4 instances returned lengths {1, 2, 3, 4}, never 5. That is the 0.25–0.38 TV in the table.
3. **It NaNs when the models agree.** If p_i = 1 and M_b(·|X^i) = M_s(·|X^i), for example when top-k collapses both onto one token, every weight is zero and `np.random.choice` raises `probabilities contain NaN`. The next step then has h = 1, so τ > i is certain and the 0/0 value doesn't matter (0 and 1 both give TV 3e-16). It just must not crash.

The fix:

```python
for token_index, token_value in enumerate(list(drafts) + [0]):   # γ+1 steps; padded id is never read
    ...
    s = sampling_weights.sum()
    if s == 0:            # p_i = 1 and M_b == M_s here: τ > i is certain
        continue
    sampling_weights /= s
```

Over 300k runs, the patched sketch produced every length 1–4 at γ = 3, and its first-token distribution matched the target (0.0582/0.2040/0.7378 vs 0.0579/0.2052/0.7369).

## Check 3: block verification is a queue

Take logs. With W_i = −log p_i and X_i = −log r_i:

```
W_i = max(0, W_{i-1} + X_i)
```

That is the **Lindley recursion**: the waiting time of a G/G/1 queue. Token verification accumulates Σ max(0, X_j) instead. Under the drafter E[X] = KL(M_s‖M_b) ≥ 0, so p_i still decays. Keeping W near zero for n steps means tilting the walk to zero drift, and by large deviations the cheapest tilt gives

```
token:  E[keep X^n] = (1 − TV)^n
block:  E[p_n]      ≈ ρ_C^n · n^(−3/2),   ρ_C = min_{θ∈[0,1]} Σ_x M_s(x)^(1−θ) · M_b(x)^θ
```

ρ_C is the **Chernoff coefficient** of drafter and target. Since min(a, b) ≤ a^(1−θ) b^θ, ρ_C ≥ 1 − TV always: Theorem 2 in asymptotic form. On the paper's toy the walk lives on a lattice, so E[p_n] is exact:

| depth n | block E[p_n] | token (2/3)^n |
|---|---|---|
| 10 | 1.66e-1 | 1.73e-2 |
| 100 | 1.01e-4 | 2.46e-18 |
| 399 | 3.76e-13 | 5.49e-71 |

Fitting log E[p_n] + 1.5·log n over n ∈ [300, 400] gives a rate of **0.9431**, against a predicted ρ_C = 2√(2/9) = 0.9428. Deep in the draft, block acceptance is governed by a Bhattacharyya-like overlap. Total variation, which every speculative-decoding analysis is built on, governs only token verification.

## What this says about the paper's 8%

Figure 4 (PaLM-2-S ← PaLM-2-XXS) lists token-verification block efficiency of 2.89/3.23/3.41 at γ = 4/6/8. The i.i.d. model BE = (1 − α^(γ+1))/(1 − α) fits all three with one **α = 0.722**.

α does not determine the block gain. I built drafters with mean 1 − TV = 0.722, and so identical token curves. Each mixes contexts where the drafter is exact with contexts where its logits carry Gaussian noise σ (vocabulary 2,000, 200k chains, i.i.d. positions):

| exact-agree fraction | noise σ | ρ_C | token BE γ=8 | block BE γ=8 | gain γ=8 | gain γ=32 |
|---|---|---|---|---|---|---|
| 0.00 | 0.7 | 0.941 | 3.48 | 4.29 | +23.3% | +62.6% |
| 0.26 | 1.0 | 0.917 | 3.40 | 3.92 | +15.3% | +36.7% |
| 0.48 | 1.5 | 0.879 | 3.40 | 3.65 | +7.2% | +16.0% |
| 0.58 | 2.0 | 0.846 | 3.41 | 3.53 | +3.5% | +7.6% |
| 0.71 | 5.0 | 0.753 | 3.40 | 3.40 | +0.1% | +0.2% |
| **paper** | | | **3.41** | **3.70** | **+8.5%** | — |

The paper's block numbers (2.99/3.43/3.70) fall between the ρ_C ≈ 0.88 row (2.96/3.38/3.65) and the 0.92 row. Exact agreement gives r = 1, which never builds credit. Diffuse disagreement produces r > 1 tokens that repay debt. That is consistent with the paper's temperature table, where the gain rises from +3.7% at T = 0.2 to +8.7% at T = 1.0. Real positions are correlated, so this is a consistent fit, not a validation. It does say what to measure.

## Estimate your gain from logs you already have

Token verification already computes r for every drafted token. Log it:

```python
import numpy as np
from scipy.optimize import minimize_scalar

def block_vs_token(r, gammas=(4, 8, 16), chains=200_000, rng=np.random.default_rng(0)):
    r = np.asarray(r)                                   # logged p(x)/q(x) on drafted tokens
    alpha = np.minimum(1, r).mean()                     # 1 - TV: token-verification rate
    rho = minimize_scalar(lambda t: np.mean(r**t), bounds=(0, 1), method="bounded").fun
    R = r[rng.integers(0, len(r), (chains, max(gammas)))]
    tok = np.cumprod(np.minimum(1, R), axis=1).mean(0)
    p, blk = np.ones(chains), []
    for i in range(R.shape[1]):                         # Lindley recursion in probability space
        p = np.minimum(1, p * R[:, i]); blk.append(p.mean())
    gains = {g: (np.sum(blk[:g]) - tok[:g].sum()) / (1 + tok[:g].sum()) for g in gammas}
    return alpha, rho, gains
```

If ρ_C is barely above α, the switch is safe (Theorem 2) but gains little. If ρ_C is near 1, re-tune γ too. In the noise-only row, draft position 32 is still worth 0.019 tokens under block verification versus 0.00004 under token verification.

## Verdict

- **Theorem 1 (lossless): confirmed** by exact enumeration, TV ≤ 2.3e-16. The paper's 10/9 → 11/9 toy reproduces.
- **Appendix A sketch: broken.** It doesn't run, never accepts the full draft (TV 0.25–0.38), and NaNs on agreeing positions. Loop γ+1 times and skip all-zero weights.
- **New closed form:** −log p_i is a Lindley queue, so depth-n acceptance decays at the Chernoff coefficient, not 1 − TV (0.9431 vs 0.9428).
- **The 5–8% headline belongs to the model pair, not the algorithm.** At the paper's token curve, the γ = 8 gain spans 0.1%–23% depending on ρ_C, which you can measure offline.
