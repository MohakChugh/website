---
title: "Dr. GRPO and DAPO, Audited: GRPO's 1/|o| Makes Truncated Rollouts Invisible to the Length Gradient, Parks the Policy at ~60% Truncation, and Std-Normalization Only Halves the Difficulty Penalty"
date: 2026-12-22
tags: [reinforcement-learning, llm, grpo, policy-gradient, reproducibility]
excerpt: "Dr. GRPO (COLM 2025) and DAPO (2025) both blame GRPO's per-response 1/|o| loss normalization for runaway response length. I reduced the length decision to a single stop-logit and computed each estimator's fixed point. GRPO's stop-logit gradient collapses to Σ Âᵢ·stopᵢ/Lᵢ: truncated rollouts contribute nothing except through the group mean. It settles at 58–67% truncation for caps from 2K to 16K tokens and halves expected reward (0.27 vs 0.62). Dr. GRPO and DAPO's token-level loss land within 0–6% of the true optimum. DAPO's overlong filtering pushes the fixed point back to 18% truncation, and its soft punishment pulls it 19% below optimum. 'Difficulty bias' is real, but it flattens the weighting rather than inverting it: a 1-of-16 question still gets 48% of a 50/50 question's weight."
---

GRPO normalizes group rewards and then averages the PPO loss twice: over the tokens of each response, then over the responses in the group. Two 2025 papers argue that this second normalization is a bug.

- **Dr. GRPO** (Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, COLM 2025, [arXiv 2503.20783](https://arxiv.org/abs/2503.20783)) blames a *length bias* on dividing by `|oᵢ|` and a *difficulty bias* on dividing by the group's reward std. It drops both and divides by a constant `MAX_TOKENS`.
- **DAPO** (Yu et al., [arXiv 2503.14476](https://arxiv.org/abs/2503.14476)) keeps std, switches to a *token-level* loss `1/Σᵢ|oᵢ|`, and adds Clip-Higher (`ε_low=0.2, ε_high=0.28`), dynamic sampling, and overlong filtering/punishment. That takes Qwen2.5-32B from 30 to 50 on AIME24 avg@32; the token-level loss accounts for +1.

Neither paper quantifies the length effect, so I built the smallest model in which length is the only thing a policy can learn.

## The four reductions

All four apply the same per-token PPO loss `ℓ` (ratio × advantage, clipped). They differ only in the weight each token gets:

```python
A   = R - R.mean(1, keepdims=True)                  # (groups, G)
An  = A / (R.std(1, ddof=1, keepdims=True) + 1e-4)  # GRPO / DAPO advantage
w_pg   = A                                 # textbook PG: sum over tokens
w_grpo = An / L                            # per-response mean, then group mean
w_dr   = A  / MAX_TOKENS                   # Dr. GRPO, Listing 1
w_dapo = An / L.sum(1, keepdims=True)      # DAPO Eq. 12 as written (per group)
```

Dr. GRPO's Listing 1 notes that the per-response `masked_mean(..., dim=-1)` used by OpenRLHF already had this bias before GRPO existed.

## A one-parameter length model

The policy has one parameter: θ, the logit of a per-token stop probability `s = σ(θ)`. Length is geometric, rollouts are cut at `MAX`, and truncated rollouts score 0. Under that model, the score function for the stop decision is exact:

```text
stopped at L:  ∂θ log π(o) = 1 − s·L
truncated:     ∂θ log π(o) = −s·MAX      (and |o| = MAX)
```

Substitute this into each weighting and use `Σᵢ Âᵢ = 0` within a group:

```text
PG:    Σᵢ Âᵢ·stopᵢ − s·Σᵢ Âᵢ·Lᵢ        → compares arithmetic-mean lengths
GRPO:  Σᵢ Âᵢ·stopᵢ / Lᵢ               → the −s term cancels exactly
```

The GRPO line matches direct Monte Carlo exactly (−453.105 both ways). Two consequences:

1. **Truncated rollouts are invisible to GRPO's length gradient.** A response that hits the cap has `score/|o| = −s`, which cancels against the group sum. It acts only through the group mean.
2. **The stopped rollouts are compared by harmonic mean.** With a 1/L weight, the shortest responses dominate. When short responses are the wrong ones ("gave up early"), every group says *go longer*.

Dr. GRPO says longer responses "are penalized less". In this model, the longest ones are not penalized through the length channel at all.

## Fixed points

For each estimator I bisected θ on the sign of its expected gradient (20,000 groups of G=16 per evaluation), using two correctness curves `q(L)`:

| Estimator | Monotone `q = 0.8(1−e^(−L/300))`: mean length (uncapped) / E[R] | Give-up + ramble (log-normal, peak 600): mean length / E[R] |
|---|---|---|
| PG, sum over tokens | 1,357 / **0.616** | 685 / **0.427** |
| GRPO `1/|o|` + std | **8,848 / 0.271** | **5,433 / 0.148** |
| Dr. GRPO `1/MAX` | 1,361 / 0.616 | 686 / 0.428 |
| DAPO Eq. 12 `1/Σ|o|` + std | 1,415 / 0.617 | 725 / 0.427 |

A grid search over θ puts the true argmax at 1,340 (E[R] = 0.617), so PG and Dr. GRPO find the optimum. GRPO settles 6.5× longer in the monotone case. With `MAX=4096`, that geometric mean truncates `exp(−4096/8848)` = **63%** of rollouts, and expected reward falls by more than half.

The GRPO fixed point is a genuine root: its expected gradient goes from −0.044 at mean length 2,000 to −0.0012 at 8,000 to +0.0015 at 12,000. It is also one to three orders of magnitude weaker than PG's (+1.8 to +3.6) over that range.

The cap only sets the scale:

| `MAX` | PG truncation / E[R] | GRPO truncation / E[R] |
|---|---|---|
| 2,048 | 8% / 0.520 | **67%** / 0.223 |
| 4,096 | 5% / 0.616 | **63%** / 0.271 |
| 8,192 | 3% / 0.685 | **60%** / 0.303 |
| 16,384 | 2% / 0.731 | **58%** / 0.325 |

GRPO's fixed point moves with the cap and keeps roughly 60% of rollouts truncated. A bigger generation budget doesn't help: GRPO grows into whatever budget it's given.

## DAPO's token-level loss: nearly fixed, with a residual

DAPO's `1/Σ|o|` weights every token in a group equally, so the within-group bias disappears. Eq. 12 as written normalizes **per question**, though. Groups that happen to run long get a smaller per-token weight, and that leaves a ~6% long bias (1,415 vs 1,340; 725 vs 685). It costs nothing in E[R] here.

Normalizing over the whole minibatch instead (verl's `token-mean`) removes it. That version matches Dr. GRPO's direction exactly and differs only by a scalar per step: it is Dr. GRPO with the learning rate multiplied by `MAX_TOKENS / L̄`. When mean response length grows 4× during training, the per-token step shrinks 4×, and this happens implicitly. Teams switching between the two should retune the learning rate.

## Overlong filtering reintroduces part of the drift

DAPO's first ablation step, "+ Overlong Filtering" (30 → 36), masks truncated samples out of the loss. Like GRPO's 1/L, that deletes the only term penalizing runs past the cap. I kept truncated samples in the advantages and masked only their loss:

| Variant (`MAX=4096`, cache scaled to 4096/20480 of the cap) | Truncation | E[R] |
|---|---|---|
| DAPO token-level, no filter | 6% | 0.616 |
| DAPO + overlong filtering | **18%** | 0.564 |
| PG + overlong filtering | 19% | 0.560 |
| DAPO + soft overlong punishment (Eq. 13) | 2% | 0.608 |

Filtering moves the fixed point 71% longer and costs 8% of reward. Soft punishment, a linear penalty that reaches −1 over the last `L_cache` tokens, overcorrects to a mean length of 1,088, 19% below the optimum. That costs only ~1.5%, because shorter-than-optimal is the cheap side of the curve. DAPO's actual reason for filtering is reward noise, which this model can't capture, so the 30 → 36 gain stands. What the model does show is the direction of the length effect.

## "Difficulty bias" flattens the weighting rather than inverting it

Dr. GRPO says questions with low reward std "are given higher weights". That's true **per response**. Take a group of 16 with one correct answer: the sample std is exactly 0.25, so the correct response gets `Â = (15/16)/0.25 = 3.75` and each wrong one gets −0.25.

The total gradient a question contributes is different. With binary rewards, `Σᵢ Âᵢ ∇log π(oᵢ)` factors into a question weight times the difference between the mean scores of correct and incorrect responses:

```text
no std (Dr. GRPO):  weight ∝ p(1−p)
with std (GRPO):    weight ∝ √(p(1−p))
```

At `p = 1/16` versus `p = 1/2`, that gives 0.234 without std and 0.484 with std. GRPO up-weights extreme questions **2.07×** relative to Dr. GRPO, but they still get under half the weight of a 50/50 question. With `∇p = p(1−p)∇logit`, std normalization sits halfway between the plain gradient and the Bernoulli natural gradient, which makes it a preconditioner choice more than a bug.

The bigger cost at the extremes is groups where std = 0, so every Â is zero. DAPO's dynamic sampling filters these out:

```python
for p in (0.5, 0.9, 0.95, 0.99):
    print(p, p**16 + (1-p)**16)   # 3e-05, 0.185, 0.440, 0.851
```

Once a question reaches 95% solve rate, 44% of its 16-sample groups are wasted rollouts.

## Clip-Higher, checked

DAPO's example is correct: at `ε = 0.2`, a token at `π_old = 0.01` can rise only to 0.012, while the nominal cap for a token at 0.9 is 1.08. The upper clip has no effect once `π_old > 1/(1+ε)`, which is 0.833 at 0.2 and 0.781 at `ε_high = 0.28`. For low-probability tokens, Clip-Higher raises the log-probability gain per rollout 1.35× (`ln 1.28 / ln 1.2`).

## Caveats

Real stop probabilities depend on context; this model isolates the length channel only. The scale of each fixed point depends on the `q(L)` I chose. Two results do not depend on it: the sign of the bias, and the fact that GRPO's length gradient ignores truncated rollouts. Both follow from the closed form.

## Takeaways

- With `1/|o|`, truncated rollouts give no length gradient, and GRPO settles near 60% truncation at every cap I tested.
- Dr. GRPO's `1/MAX_TOKENS` and minibatch token-mean point the same way. They differ only by a learning rate that scales with length.
- Overlong filtering removes the length penalty again. Pair it with a length penalty in the reward.
- Std normalization changes question weights from `p(1−p)` to `√(p(1−p))`. At the extremes, the bigger waste is groups with zero variance.
