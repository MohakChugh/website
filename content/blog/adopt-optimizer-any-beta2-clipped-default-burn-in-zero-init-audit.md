---
title: "ADOPT, Audited: The Any-β2 Adam Fix Works, but the Shipped t^(1/4) Clip Brings β2 Back With a Burn-in of k² to k⁴ Steps"
date: 2026-12-09
tags: [optimization, adam, deep-learning, convergence, numerical-methods]
excerpt: "ADOPT (NeurIPS 2024) fixes Adam's non-convergence for any β2 with two changes: normalize by the previous second moment, then apply momentum. On the paper's own toy problem I reproduced it: unclipped ADOPT heads to the optimum at every β2, while Adam sits at the wrong boundary. The official PyTorch optimizer ships a different algorithm by default, a clipped variant with c_t = t^(1/4). Clipping an unbiased heavy-tailed gradient biases it. On the k=50 toy the drift points the wrong way until t ≈ c*⁴ steps, which is 2,165 at β2=0.9999 and 5.6 million at β2=0.1. After 100k steps the default is still pinned at θ = +0.999. The clip is not optional either: behind a zero-initialized output layer it fires on 55–59% of coordinates for the first 300 steps."
---

Reddi et al. (2018) built a one-dimensional convex problem where Adam settles at the worst point. AMSGrad's fix needs a uniform gradient bound; β2 schedules need the problem known in advance. **ADOPT** (Taniguchi et al., [arXiv 2411.02853](https://arxiv.org/abs/2411.02853), NeurIPS 2024) claims the optimal O(1/√T) rate for smooth nonconvex objectives, for *any* β2, assuming only a bounded second moment.

I reimplemented every variant in numpy, re-ran the paper's toy, and read the [official implementation](https://github.com/iShohei220/adopt). The theory holds up; the library default does not behave like the algorithm the paper evaluates.

## The two changes

In Adam, the denominator √v_t includes the current gradient g_t, so a rare large gradient inflates its own denominator and is damped exactly when it carries the most information. For RMSprop, Theorem 3.1 turns this into a constant term proportional to −log β2/√(1−β2) that doesn't shrink with T: the iterate only reaches a ball around a stationary point.

ADOPT makes two changes:

1. **Decorrelate.** Normalize g_t by v_(t−1), which carries no information about g_t. Given the past, E[g_t/√v_(t−1)] = ∇f/√v_(t−1).
2. **Reorder.** Normalize each gradient *before* it enters the momentum buffer. Adam-style momentum over raw gradients still correlates with v_(t−1), because both contain g_(t−1), g_(t−2) and so on.

```python
# ADOPT, Algorithm 2/3 of the paper; matches the official impl
if t == 0:
    v = g * g                         # step 0: initialize v, no parameter update
else:
    u = g / np.maximum(np.sqrt(v), eps)   # normalize by the PREVIOUS v
    u = np.clip(u, -c_t, c_t)             # official default: c_t = t ** 0.25
    m = b1 * m + (1 - b1) * u             # momentum over normalized grads
    theta -= lr * m
    v = b2 * v + (1 - b2) * g * g         # update v AFTER use
```

There is no bias correction: v is seeded with g_0², and the first batch only initializes v.

## Reproducing the toy

The paper's toy (Eq. 17) is f(θ) = θ on [−1, 1], with a stochastic gradient of k² with probability 1/k and −k otherwise. The gradient is unbiased (mean 1), so the optimum is θ = −1. Larger k gives heavier tails. The setup is β1 = 0.9 and α_t = 0.01/√(1+0.01t). I ran 128 seeds for 100k steps and report mean θ:

| k=50, mean θ at t=100k | β2=0.1 | 0.5 | 0.9 | 0.999 |
|---|---|---|---|---|
| Adam | +0.986 | +0.998 | +0.999 | +0.596 |
| AMSGrad | +0.257 | +0.254 | +0.254 | +0.452 |
| ADOPT (unclipped) | **−0.446** | **−0.445** | **−0.352** | **−0.200** |
| ADOPT (official default, clipped) | +0.999 | +0.998 | +0.993 | +0.675 |

The first three rows match the paper. Adam fails at k=50 even at β2 = 0.999. AMSGrad crawls, because its bound depends on the k² gradient magnitude rather than the k³ second moment. Unclipped ADOPT moves toward −1 at every β2, though it hasn't *arrived* by 100k steps (k=10 reaches −0.99).

The last row is the configuration most users actually run, and it is pinned at the wrong boundary.

## Why the shipped default fails

The paper's experiments say explicitly, "we use the vanilla ADOPT algorithm in Algorithm 1 and do not use the clipped version." The clipped version (Algorithm 2) exists for a different problem: near-zero v_0 causing huge first steps. The theory covers it when c_t = Θ(t^(1/4)), since the bias clipping introduces vanishes asymptotically. The released optimizer sets `clip_lambda=lambda step: step**0.25` by default, and the paper's recommended-hyperparameters table (Table 5) lists c_t = t^(1/4).

Clipping a heavy-tailed, unbiased gradient biases it toward the frequent sign. Here all the signal sits in the rare large gradient; clip it and the expected update points toward +1. The toy's gradients don't depend on θ, so the clipped drift is a property of the gradient process alone. I found the c* where E[clip(g_t/√v_(t−1), c)] changes sign; with c_t = t^(1/4), the drift points the wrong way until t* = c*⁴:

```python
u = (g / np.sqrt(v_prev))[burn:]        # 4M simulated steps
lo, hi = 0.0, u.max()
for _ in range(60):                     # bisect: clipped drift < 0 below c*
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if np.clip(u, -mid, mid).mean() < 0 else (lo, mid)
t_star = hi ** 4
```

| k | β2=0.1 | 0.5 | 0.9 | 0.999 | 0.9999 |
|---|---|---|---|---|---|
| 10: c* / t* | 8.82 / 6,038 | 8.32 / 4,792 | 4.50 / 411 | 2.73 / 56 | 2.73 / 55 |
| 50: c* / t* | 48.6 / **5,593,056** | 48.5 / 5,538,980 | 47.0 / 4,893,962 | 7.14 / 2,600 | 6.82 / **2,165** |

Both ends have closed forms:

- **β2 → 1.** v converges to E[g²] = k³ + k² − k. A rare gradient normalizes to about √k, and the zero crossing is c* = (k²−k)/√(k³+k²−k). That gives 6.86 for k=50, so t* = 2,219, against 2,165 simulated. The burn-in is about **k²** steps.
- **β2 → 0.** v_(t−1) is roughly the previous squared gradient, which is usually k². A rare gradient then normalizes to k²/k = k, so c* ≈ k and the burn-in is about **k⁴** steps: 6.25M predicted, 5.6M measured.

The trajectories agree. At k=10 and β2=0.1 the clipped default sits at +0.67 at t=10k, just past t* = 6,038, and catches vanilla ADOPT (−0.987) by 100k. At k=50 and β2 ≤ 0.9, t* is in the millions and nothing moves.

ADOPT's selling point is that β2 stops mattering, and the clip brings it back. A small β2 makes v_(t−1) track the last few gradients, so normalized outliers get larger and more of them are clipped. Across this table the burn-in varies by a factor of 2,600 depending only on β2.

## The clip is not optional

The obvious response is to turn the clip off. The paper's motivating case shows why that also fails. Consider a parameter whose gradient at step 0 is exactly zero, such as the hidden layer behind a zero-initialized output layer. Then v_0 = 0, and the first real gradient is divided by ε = 1e-6. Because there is no bias correction, v only reaches its true scale after about 1/(1−β2) steps, which is 10,000 at the recommended β2 = 0.9999. Normalized gradients stay inflated by about √(10⁴/t) for the whole warm-up.

I trained a 2-layer tanh MLP for regression with a zero-initialized output layer: 8 seeds, 3,000 steps, lr 1e-3, recommended β/ε.

| | median MSE @100 | @3000 | worst seed @3000 | max abs(u) |
|---|---|---|---|---|
| Adam (bias-corrected) | 0.159 | 0.0076 | 0.0126 | n/a |
| ADOPT unclipped | 0.058 | 0.0047 | **0.0722** | 1,670 |
| ADOPT clipped (default) | 0.145 | 0.0062 | 0.00985 | 692 |

Unclipped ADOPT has the best median and the worst tail: one seed ends about 7× worse than any clipped run. The clip earns its place. Measured per layer, it is not a rare safety net:

```
clip fraction       t<300   300-1500   1500-3000
W1 (behind W2=0)    0.548   0.085      0.004
b1                  0.592   0.123      0.006
W2 (output)         0.043   0.001      0.000
```

For the first 300 steps, more than half of the hidden layer's normalized gradients are clipped to ±c_t, close to sign-SGD with a growing step. That's harmless here because those gradients aren't heavy-tailed. In the toy, the same mechanism discards the signal.

## A smaller note

**Algorithm 1 is not equivalent to Algorithm 3.** Algorithm 1 initializes m_1 = g_1/max(√v_0, ε) without the (1−β1) factor. Algorithm 3 and the code start from m_0 = 0. With β1 = 0.9, Algorithm 1's first step is 10× larger, and that excess decays as β1^t. In the toy this moves results slightly (k=50, β2=0.999: −0.129 vs −0.200 at 100k). Algorithm 1 also lists a β3 it never uses.

## What to take away

- **The theory holds.** Unclipped ADOPT moved toward the optimum at every β2 where Adam failed.
- **Check which algorithm you are running.** The paper's experiments use vanilla ADOPT. The library default is clipped with c_t = t^(1/4). That variant only converges asymptotically, and on heavy-tailed gradients its wrong-direction burn-in runs from about k² to k⁴ steps, depending on β2.
- **The clip and the missing bias correction trade off against each other.** The clip exists because v starts from g_0² with no bias correction, so a zero gradient at step 0 leaves v under-scaled for about 1/(1−β2) steps. A per-coordinate warm-up for v, for example seeding v from the first *nonzero* gradient, would address that cause directly and leave heavy-tailed signal unclipped. I have not tested it.
- **If your gradients are heavy-tailed** (RL returns, rare-token embeddings, diffusion noise), set `clip_lambda=None` and handle zero-init layers another way, or raise the clip constant. Either way, log the clip fraction per parameter group.

Setup: numpy reimplementations of Adam, AMSGrad, ADOPT (Algorithms 1 and 3) and the official clipped update, checked line by line against `src/adopt/adopt.py`. Toy: 128 seeds, 100k steps, projection onto [−1, 1]. c*: bisection on 4M simulated gradient steps per (k, β2). MLP: 8×64 tanh, batch 64, 512 samples.
