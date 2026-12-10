---
title: "Forgetting Attention's Free Sparsity, Audited: The Printed Boundary Search Skips the Diagonal, Block Granularity Caps Local Heads at 94–98%, and a Ratio Bound Removes Another 15–25% of Kept FLOPs"
date: 2026-12-10
tags: [attention, transformers, gpu-kernels, sparsity, numerical-precision]
excerpt: "The Forgetting Transformer (ICLR 2025) adds a scalar forget gate to softmax attention. Adaptive Computation Pruning (COLM 2025) uses the resulting decay to skip about 70% of attention FLOPs while guaranteeing that the skipped attention mass stays below e^-10. I checked the proof, transcribed the pseudocode, and compared it with the Triton kernel. The proof holds. The printed Algorithm 1 is wrong on 2,000 of 2,000 random inputs: it skips each row's boundary block, including the diagonal. The shipped kernel is correct. Block tiling caps a head that forgets instantly at 93.9% savings at 4k and 98.4% at 16k. A bound that compares pruned decay mass with kept decay mass, instead of using a log L union bound, is just as provably safe and cuts another 15–25% of the FLOPs ACP keeps on mid-decay heads. The fp32 cumsum that every tile subtracts from loses 0.06–0.23 nats at 128k context."
---

The **Forgetting Transformer** (FoX, Lin et al., [arXiv 2503.02130](https://arxiv.org/abs/2503.02130), ICLR 2025) adds the decay term of linear attention and SSMs to ordinary softmax attention. Each head computes a scalar gate per token, `f_t = sigmoid(w_f·x_t + b_f)`, and the attention logit for query `i` and key `j` gains a bias:

```
D_ij = log f_{j+1} + ... + log f_i   = c_i - c_j,    c_t = Σ_{l≤t} log f_l
o_i  = softmax_j( q_i·k_j/√d + D_ij ) v
```

FoX uses no RoPE: the forget gate provides the positional signal. Because `D = c·1ᵀ − 1·cᵀ`, a FlashAttention tile only needs two extra length-B vectors, `c[m]` and `c[n]`, and never materializes an L×L bias. The follow-up paper, **Adaptive Computation Pruning** (ACP, Lin et al., [arXiv 2504.06949](https://arxiv.org/abs/2504.06949), COLM 2025), observes that most heads forget quickly. It reports roughly 70% fewer attention FLOPs and memory accesses, a 2–3× faster attention kernel, and no loss regression.

I read both PDFs, the [official Triton kernel](https://github.com/zhixuan-lin/forgetting-transformer), and ran every check below in numpy.

## The guarantee, and one sign slip

`D` is *coordinate-wise monotone*: moving down (later query) or left (earlier key) can only make it more negative. ACP prunes `(i, j)` when `D_ij < δ`. With `|q·k/√d| ≤ U` and `D_ii = 0`, the diagonal term lower-bounds the softmax denominator:

```
A_ij ≤ exp(s_ij − s_ii + D_ij) ≤ exp(2U + D_ij)
δ = −2U − log L + log ε   ⇒   Σ_pruned A_ij < L · ε/L = ε
```

Appendix A states this correctly; the inline version in §3 prints `exp(2U − D_ij)`, a sign typo (with `D_ij` negative it would be huge), not a flaw in the proof. The paper sets `ε = e^-10`. FoX (Pro) has `d_head = 64` and QK-norm, so with unit RMSNorm gains `U = γ_q·γ_k·√d = 8`. That gives `δ = −34.3` at 4k and `−35.7` at 16k. The repo's `"auto"` mode uses the actual max query and key norms and, correctly, `log N` over keys.

## Algorithm 1 as printed skips every boundary block

Since `D` is monotone, the pruned region is a staircase in the lower-left of the block grid. For each query block `m`, you find the first key block `n_m` whose top-right entry `c[mB] − c[(n+1)B−1]` is at least `δ`. One pointer moves left to right across all rows, so the search is linear. The paper's pseudocode does:

```
l ← 1
for m in 1..M:
    Dmax ← −∞
    while Dmax < δ:
        Dmax ← (c[m])_1 − (c[l])_Bk
        l ← l + 1
    n_m ← l
```

The increment happens after the test that succeeded, so `n_m` lands one block past the boundary. Because `Dmax` resets to −∞, the loop body runs at least once per row. That means `n_m ≥ m + 1` on every row, so the diagonal block, which the paper itself says is never pruned, gets skipped, and the last row indexes past the grid. I transcribed it literally and compared it with brute force on 2,000 random gate sequences (L=1024, B=64, `δ` from −5 to −60):

```
repo == brute on all 2000; paper Alg1 wrong on 2000; out-of-range index on 2000
near-global head  brute [0, 0, 0, 0, 0, 0]   paper [1, 2, 3, 4, 5, 6]
```

On a head that barely decays, the printed algorithm drops all of its context. The shipped `_find_start_index_kernel` is correct: it evaluates first and advances only while `c[mB] − c[s+B−1] < δ`. If you port ACP to another kernel stack (CUTLASS, ThunderKittens, a decode path), port the Triton code, not the PDF.

## The block-granularity ceiling

ACP prunes whole tiles. The top-right entry of the sub-diagonal block `(m, m−1)` compares two *adjacent* tokens, so that block can only be pruned if a single `log f` falls below −34. Even a head that forgets instantly keeps two blocks per row, which gives a ceiling of `1 − (2M−1)/(M(M+1)/2)`. I simulated heads with `log f = logsigmoid(z)`, `z ~ N(μ, 1)`, B = 64:

| mean log f | ACP pruned @4k | ACP pruned @16k |
|---|---|---|
| −0.004 | 0.0% | 21.7% |
| −0.029 | 47.7% | 84.6% |
| −0.076 | 75.3% | 93.1% |
| −0.8 and below | **93.9%** (ceiling) | **98.4%** (ceiling) |

So "longer context gives bigger savings" is partly geometry: the decay window is a fixed number of tokens (`|δ|/|log f|`) while `δ` grows only by log L, so a local head's kept fraction shrinks roughly as `1/L`. Past the ceiling only smaller tiles help. The paper's per-head histograms are bimodal (heads near the ceiling or near 0%), so its ~70% average at 4k implies about three-quarters of heads are local (0.75 × 93.9% ≈ 70%). That fraction is my inference, not a reported number.

## A tighter bound that is just as safe

ACP's `−log L` term is a union bound. It assumes every pruned key could carry the maximum weight `ε/L`. But the pruned keys are exactly the ones with geometrically decayed `D`, and the softmax denominator also contains every *kept* key, not just the diagonal. Using `s ∈ [−U, U]` on both the numerator and the denominator gives

```
Σ_{j pruned} A_ij  ≤  e^{2U} · Σ_{j pruned} e^{D_ij}  /  Σ_{k kept} e^{D_ik}
```

This is still a worst case over all `q`, `k` within the norm bound, so it is just as provably safe. It costs one prefix log-sum-exp of `−c`, which the boundary pass can compute in the same linear sweep. It stays monotone (a later query only adds kept mass), so the two-pointer search survives, and the first row of each tile is still the binding one.

```python
P = np.logaddexp.accumulate(-c)                  # log Σ_{j≤t} e^{-c_j}
def can_prune_before(s, i):                      # prune keys [0, s*B) for query row i
    pruned = P[s*B - 1]                          # (+ c_i cancels in the ratio)
    kept   = np.logaddexp.reduce(-c[s*B : i+1])  # prefix-difference in a real kernel
    return 2*U + pruned - kept <= log_eps
```

Same heads, same ε, same `U`:

| mean log f | @4k: ACP → ratio bound | kept FLOPs removed | @16k: ACP → ratio bound | kept FLOPs removed |
|---|---|---|---|---|
| −0.004 | 0% → 0% | 0% | 21.7% → 37.3% | 19.9% |
| −0.029 | 47.7% → 57.8% | 19.3% | 84.6% → 88.3% | 24.6% |
| −0.076 | 75.3% → 79.9% | 18.7% | 93.1% → 94.7% | 22.3% |
| ≤ −0.8 | ceiling | 0% | ceiling | 0% |

With constant decay `a`, the `log L` term (8.3–9.7 nats) is replaced by the log of the kept decay mass, which tends to `−log(1−e^{a})` for a wide window, so the effective `|δ|` drops from about 36 to about 26 nats. The gain lands on mid-decay heads, grows with context, and is zero for heads already at the tile ceiling.

## The cumsum is an fp32 cancellation

Every tile computes `D = c_i − c_j` from two *absolute* prefix sums. The repo rightly asserts fp32 for `log_fgate` and its cumsum, but `|c|` grows linearly with position: for mean `log f = −0.8`, about 13k at 16k tokens and 106k at 128k, while a local head only cares about small `D` near the diagonal. Max error in `D` within 64 tokens of the diagonal, against float64:

| mean log f | L | sequential fp32 cumsum | correctly-rounded fp32 `c` (floor) |
|---|---|---|---|
| −0.075 | 16k / 128k | 0.001 / 0.007 | 0.0001 / 0.001 |
| −0.81 | 16k / 128k | 0.007 / **0.059** | 0.001 / 0.008 |
| −3.07 | 16k / 128k | 0.031 / **0.233** | 0.004 / 0.031 |

Within the 16k training context this is at or below bf16 rounding (about 0.004 relative). At 128k inference, local heads get 6% (0.059 nats) to 26% (0.233) position-dependent weight noise on their nearest keys, purely from storage format. GPU scans accumulate less error than numpy's sequential cumsum, so real kernels land between the columns, but even perfect fp32 storage hits the floor. The cheap fix is to anchor `c` per tile (block offsets plus block-local sums) so near-diagonal tiles subtract small numbers.

## What I checked and what I didn't

- **Holds:** the ε guarantee, the monotone staircase, the boundary search *as implemented*, and decode-time eviction. Although `δ` drifts with `log L`, every later eviction needs decay that also hits earlier tokens, so the evicted mass stays below ε (worst case e^-11.0 over 300 bursty 4k-step traces).
- **Wrong in print:** Algorithm 1 (off-by-one, skips the diagonal, indexes out of range) and the inline sign of the §3 bound.
- **Mine, not theirs:** the ratio bound, the tile ceiling, and the fp32 measurements. I did not retrain a FoX model; real gains depend on gate statistics the paper shows only as savings histograms.

The idea holds up: forget gates buy data-dependent sliding-window attention with a provable error bound for one linear pre-pass. Port the boundary search from the code, swap the union bound for the ratio bound, and re-anchor the cumsum before going to 128k.
