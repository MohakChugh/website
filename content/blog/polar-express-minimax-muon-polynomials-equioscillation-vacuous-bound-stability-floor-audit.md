---
title: "Polar Express, Audited: Minimax Muon Polynomials Equioscillate 241 Times, the Super-Exponential Bound Is Vacuous at T=5, and the 0.236 Stability Floor Holds Only at Step 1"
date: 2026-12-15
tags: [optimizers, muon, numerical-linear-algebra, approximation-theory, reproducibility]
excerpt: "Polar Express replaces Muon's hand-tuned Newton–Schulz quintic with a greedy sequence of minimax-optimal odd polynomials. I regenerated its coefficients (matching to 5e-9), then checked the error arithmetic. At the five iterations used for training, the worst-case singular value error is 0.113 for the optimal sequence and 0.160 for the stabilized one that ships. The super-exponential bound of Theorem 3.3 gives 0.99976 there, so it says nothing. The composite polynomial has 242 interior extrema and 241 of them reach the full error. That makes the worst case the typical case: on a flat Gaussian spectrum You's heuristic gets a 5× lower RMS error at T=5, and Polar Express wins on power-law spectra. The p(x)/x ≥ 0.236 stability floor in the paper holds at step 1 but drops to 0.115 at steps 2–3 for the coefficients that ship."
---

**Polar Express** (Amsel, Persson, Musco, Gower; [arXiv 2505.16932](https://arxiv.org/abs/2505.16932), ICLR 2026, [code](https://github.com/NoahAmsel/PolarExpress)) replaces the polar-factor step inside Muon. Muon steps along `−polar(M) = −UVᵀ` and, avoiding an SVD, applies an odd polynomial `p(x) = ax + bx³ + cx⁵` to every singular value with matmuls alone. [Muon](/blog/muon-optimizer-newton-schulz-orthogonalized-momentum) used one fixed quintic, `(3.4445, −4.7750, 2.0315)`; Polar Express uses a different minimax-optimal one per step. Reported result: validation loss 3.340 vs 3.398 on GPT-2-Large, 1B FineWeb tokens. Every number below comes from my rerun of the offline stage, the scalar recursions, and a bf16 matrix version.

## The method in one screen

The goal is to make `p_T ∘ … ∘ p_1` approximate the constant 1 on `[ℓ, u]` in the sup norm. Theorem 3.1 shows that the greedy choice is globally optimal. Pick `p_t` as the best odd quintic on `[ℓ_t, u_t]`. Its image is then `[ℓ_{t+1}, u_{t+1}] = [p_t(ℓ_t), 2 − p_t(ℓ_t)]`, and the error after T steps is exactly `1 − ℓ_{T+1}`. Each step is a 4×4 Remez solve: equioscillate at `ℓ`, at the two interior critical points `q` and `r`, and at `u`.

```python
def optimal_quintic(l, u):                       # paper's Implementation 2
    q, r, E, old = (3*l+u)/4, (l+3*u)/4, inf, None
    while not old or abs(old - E) > 1e-15:
        old = E
        A = np.array([[l,l**3,l**5,1],[q,q**3,q**5,-1],[r,r**3,r**5,1],[u,u**3,u**5,-1]])
        a, b, c, E = np.linalg.solve(A, np.ones(4))
        q, r = np.sqrt((-3*b + np.array([-1,1])*sqrt(9*b*b - 20*a*c)) / (10*c))
    return a, b, c
```

For bf16 the shipped version adds a **cushion** (solve on `[max(ℓ_t, 0.02407·u_t), u_t]`, then rescale), a **safety factor** `p(x/1.01)`, and input normalization by `1.01·‖M‖_F`. With `ℓ = 1e-3`, my rerun matches the published `coeffs_list` to 5.2e-9 relative.

## Worst-case error per iteration

I computed the scalar error `max |1 − p∘…∘p(x)|` over a dense grid on `[1e-3, 1]`:

| iter | NS5 | Jordan | You | PE optimal | PE shipped |
|---|---|---|---|---|---|
| 3 | 0.993 | 0.959 | 0.948 | 0.860 | 0.871 |
| 4 | 0.988 | 0.860 | 0.796 | 0.546 | 0.581 |
| **5** | 0.977 | 0.529 | 0.491 | **0.113** | **0.160** |
| 6 | 0.957 | 0.318 | 0.134 | 0.001 | 0.007 |
| 12 | 0.019 | 0.318 | 0.003 | 0 | 0 |

Two of the paper's claims check out. Jordan's iteration stalls at 0.318 ("≈0.3"). Polar Express also dominates at every iteration in the worst case.

The stabilization costs something. At T = 5, the paper's training budget, it raises the worst-case error from 0.113 to 0.160. Most of that is the safety factor (0.149 alone, vs 0.124 for the cushion alone). Also, "exclude last polynomial" skips the 1.01 divisor only on entry 8, so at `steps=5` the output is centered at 0.98, not 1.

## Theorem 3.3 says nothing at T = 5

Theorem 3.3 is the super-exponential guarantee `‖polar(M) − X_T‖₂ ≤ |1 − ℓ²|^((q+1)^T)`, with `q = 2` for quintics. At `ℓ = 1e-3`:

```
T = 5   : (1 − 1e-6)^243    = 0.99976
T = 10  : (1 − 1e-6)^59049  = 0.943
T = 12  :                    0.588
```

The exact Theorem 3.1 error at T = 5 is 0.113. Muon runs entirely before the asymptotic regime, so the bound that matters is `1 − ℓ_{T+1}`, read off the scalar recursion: `ℓ` goes 0.00847 → 0.0354 → 0.140 → 0.454 → 0.887 → 0.999.

## Equioscillation makes the worst case the typical case

A minimax polynomial spreads its error evenly. The T = 5 composite has degree 3⁵ = 243, so its derivative has 242 roots. I found all 242 inside `[1e-3, 1]`, and **241 of them reach at least 99% of the maximum error**. Of those, 211 sit in `[0.1, 1]`, 26 in `[0.01, 0.1]`, and 4 below that. So a dense spectrum anywhere in the interval lands on a ±11–13% ripple. Picking the matrix to avoid the worst case doesn't help.

That matters because Muon normalizes by the Frobenius norm. A flat spectrum then fills only a narrow band: a 768×3072 Gaussian matrix lands in `[0.018, 0.054]`. Below are errors on concrete normalized spectra. "Spec" is the spectral-norm error and "rms" is the root-mean-square singular value error, which is what the Frobenius error measures.

| spectrum | T | Jordan spec / rms | You spec / rms | PE shipped spec / rms |
|---|---|---|---|---|
| Gaussian 768×3072 | 5 | 0.318 / 0.162 | **0.039 / 0.018** | 0.130 / 0.089 |
| Gaussian 1024×4096 | 5 | 0.318 / 0.160 | 0.197 / **0.032** | 0.130 / 0.091 |
| Gaussian 128×4096 | 5 | 0.318 / 0.237 | 0.083 / **0.022** | 0.130 / 0.088 |
| power law σᵢ ∝ i^−0.5 | 5 | 0.318 / 0.176 | 0.236 / 0.134 | **0.130 / 0.096** |
| power law σᵢ ∝ i^−1 | 5 | 0.523 / 0.289 | 0.484 / 0.254 | **0.150 / 0.086** |
| Gaussian 768×3072 | 6 | 0.318 / 0.218 | 0.004 / 0.003 | **0.003 / 0.001** |

On flat spectra at T = 5, You's heuristic has 3–5× lower RMS error, because its polynomials happen to be accurate in that band while Polar Express spreads its budget over three decades. On heavy-tailed spectra, which fill `[ℓ, u]` as the minimax design assumes, Polar Express wins clearly, and by T = 6 it wins everywhere. The GPT-2 results suggest real gradients resemble the power-law rows. Still, "outperforms at every iteration" is a worst-case statement.

The lower bound `ℓ` is the bigger lever. The paper says a misguess "only delays convergence by a few iterations", but at T = 5 that is the whole budget. Here is the sequence redesigned for larger `ℓ`, tested on the 768×3072 Gaussian:

| design ℓ | Gaussian error at T=5 (spec / rms) | worst case on [1e-3, 1] |
|---|---|---|
| 1e-3 | 0.124 / 0.088 | 0.124 |
| 3e-3 | 0.0056 / 0.0040 | 0.477 |
| 1e-2 | <1e-4 / <1e-4 | 0.720 |

Tripling `ℓ` cuts the error 22× here and quadruples it for the singular values it gives up on. Per-layer `ℓ` (from aspect ratio or a running spectrum estimate) looks cheap to try; I haven't trained with it.

## The 0.236 stability floor

Appendix G explains the cushion. An unconstrained optimal polynomial on a wide interval can map a large singular value almost to zero. In bf16 that direction's relative accuracy is lost, or its sign can even flip. The text says: "whenever `ℓ_t < u_t/10` we select the update rule as though `ℓ_t = u_t/10`", which guarantees `p_t(x)/x ≥ 0.236`. It adds that "Implementation 2 uses a different factor." That factor is 0.0241, not 0.1. I measured the minimum of `p_t(x)/x` over each step's actual input range `[0, max image]`:

| step | optimal (no cushion) | shipped (0.0241 + 1.01) | text's rule (u/10) |
|---|---|---|---|
| 1 | 0.0103 | **0.239** | 0.895 |
| 2 | 0.0217 | **0.119** | 0.444 |
| 3 | 0.0867 | **0.114** | 0.431 |
| 4 | 0.293 | 0.280 | 0.390 |
| 5 | 0.649 | 0.632 | 0.570 |

The shipped constant looks tuned to hit about 0.236 at step 1, but at steps 2 and 3 the floor falls to 0.115. The rule described in the text does hold a 0.39 floor. It would also raise the T = 5 worst-case error from 0.124 to 0.192. That trade is defensible, but the paper should state it, not cite 0.236.

Frobenius normalization limits what the step-1 cushion can protect. The unconstrained `p_1` dips below 0.236 only on `[0.751, 0.885]`, and two singular values there would need `‖·‖_F² ≥ 2·0.751² = 1.13 > 1`. At most one direction, the top one of a near-rank-1 gradient, can be hit. My attempt to pack many singular values into that range was normalized out of it for exactly this reason.

In CPU bf16 runs on 512×2048 matrices (T = 5–8), the unstabilized polynomials never flipped a sign or diverged, and they stayed within 0.01 of the shipped version. What bf16 does show is a noise floor. The leading coefficients multiply to `8.2·4.1·3.9·3.3·2.3 ≈ 980` over five steps, so rounding error injected in small-σ directions is amplified about 1000×. The off-diagonal spectral error in the true singular basis grew from 0.09 to 0.18 between T = 5 and 8, while in fp32 it stayed at 0.000. That supports the paper's `ℓ ≈ ε_bf16` choice.

## What to take from it

- **The method is sound and reproduces.** Greedy minimax is optimal, the offline Remez solve is trivial, and the online cost equals Jordan's quintic.
- **Use Theorem 3.1, not 3.3.** At Muon's budget the guarantee comes from the scalar recursion: 0.113 optimal, 0.160 shipped.
- **Minimax error is typical error.** On a well-conditioned rectangular gradient, a heuristic tuned for that band beats it 3–5× in RMS at T = 5.
- **ℓ is a hyperparameter at small T**: 3× on ℓ is 22× on error.
- **The 0.236 floor holds only at step 1.** The shipped coefficients reach 0.115 at steps 2–3.
