---
title: "Pcodec, Audited: Binning Lands 0.04 Bits From Entropy, Float Normals Have 44 Monotone Pieces Not 4, and Multiply-Instead-of-Divide Costs FloatMult 0.57 Bits"
date: 2026-12-08
tags: [compression, columnar-storage, information-theory, entropy-coding]
excerpt: "Pcodec compresses numeric columns by binning: histogram bins coded with tANS, plus raw offsets inside each bin. I measured pco 1.1.0 against exact entropies. On millisecond timestamps it lands 0.036 bits/number above entropy, exactly the cost of rounding an 11-bit offset up. The paper says float normals have s = 4 monotone pieces. In latent space they have about 44, which makes Theorem 1 vacuous (25 bits of slack), yet Pco is still 0.096 bits from optimal. About 97% of the theorem's idealized excess sits in one bin: the tail. On cent prices, 92% of Pco's 0.62-bit gap is a ULP correction latent that would not exist if the decoder divided instead of multiplied."
---

Columnar formats usually compress numbers with a reversible transform followed by a byte-oriented LZ codec such as Zstd. Pcodec (Loncaric, Jeppesen, Zinberg, [arXiv 2502.06112](https://arxiv.org/abs/2502.06112), used in Zarr and CnosDB) drops the LZ stage. It maps numbers to unsigned integer *latents* and then **bins** them. The paper reports 29–94% higher compression ratio than the best alternative on six real datasets. It also proves (Theorem 1) that binning converges to the Shannon entropy at rate O(1/k) in the number of bins k.

I checked the main claims with `pcodec` 1.1.0 against exact entropies rather than other codecs.

## How binning works

The pipeline has three stages:

1. A **mode** splits each number into one or two latents. Classic mode flips float bits into an order-preserving `u32`/`u64`. IntMult writes `x = q·m + r`. FloatMult writes `x = mult·base + adj·ULP`.
2. Optional **delta encoding**: consecutive differences of order 1–7, or "lookback", a numeric analogue of LZ matches.
3. **Binning.** A histogram of about k equal-mass bins (default level 8, so k = 256) is merged by an O(k²) dynamic program. Each latent is then stored as a tANS-coded bin index plus a raw offset of `ceil(log2(width))` bits.

The DP minimizes this cost for a merged bin covering histogram bins i..j:

```python
def bin_cost(n_total, n_ij, lo, hi, M):
    # M: metadata bits per bin; alpha: ideal tANS bits; beta: raw offset bits
    alpha = math.log2(n_total / n_ij)
    beta  = math.ceil(math.log2(hi - lo + 1))
    return M + n_ij * (alpha + beta)
```

## Check 1: timestamps hit the ceiling, literally

Take a million sorted microsecond timestamps with millisecond precision and uniform gaps of 1–1999 ms. After IntMult (m = 1000) and first-order delta, the latent is uniform over 1999 values, so the entropy is log2(1999) = 10.965 bits.

| column (1M rows) | zstd-19 | shuffle+zstd-19 | pco | pco bits/num | entropy | excess |
|---|---|---|---|---|---|---|
| ms timestamps as µs (int64) | 2.63× | 3.02× | **5.82×** | 11.001 | 10.965 | +0.036 |
| cent prices (float64) | 3.49× | 1.70× | **4.69×** | 13.640 | 13.019 | +0.621 |
| bf16 stored as float32 | 2.40× | 2.91× | **3.03×** | 10.547 | 10.464 | +0.083 |
| N(0,1) float32 | 1.08× | 1.19× | **1.20×** | 26.559 | 26.464 | +0.096 |

The timestamp excess is exactly 11 − log2(1999). Pco stores each delta as one 11-bit offset. Its only loss is the `ceil` in `beta`.

I swept uniform integers on [0, W) to see how often the DP avoids that rounding. At level 8 it does in most cases, by splitting a bin into power-of-two-width sub-bins. The excess is +0.001 to +0.010 for W ∈ {1100, 1250, 1448, 1600, 1800}. But W = 2000 costs +0.035 at levels 4, 8 *and* 12: Pco keeps 11-bit offsets for that range. The appendix calls the offset `ceil` "not very impactful." That holds, but it is the one cost that stays the same as k grows.

## Check 2: the float-normal claim is wrong by 11×

Theorem 1 says that if the latent distribution is a mixture of s disjoint pieces, each with a monotone PMF, then

```
H_binned ≤ H + 3·s·log2(T) / (k − 2s)
```

The paper then states that "float normal distributions have s = 4 when represented as ordered, unsigned integer latents." The probability of one latent is `pdf(x) · ulp(x)`. The ulp doubles at every binade boundary while the pdf stays continuous, so the latent PMF jumps by 2× at each power of two. It is a **sawtooth**. Each binade on each side of zero is its own monotone piece.

For 1M samples of float32 N(0,1), I computed the true entropy per binade as h(X) − E[log2 ulp(X)] = 2.047 + 24.417 = **26.464 bits**. Then I counted binades that hold at least one expected sample: 22 per side, so s ≈ 44. Here is what the bound says at each level, next to what Pco measures:

| bins k | pco excess | bound, s = 4 | bound, s = 44 |
|---|---|---|---|
| 64 | 0.296 | 6.86 | vacuous |
| 256 | 0.096 | 1.55 | 25.1 |
| 4096 | 0.024 | 0.094 | 1.05 |

At the honest s, the bound promises nothing at the default level: 25 bits of slack on a 32-bit type. Pco is still within 0.1 bits of optimal. The result holds for a different reason than the paper's proof: each tooth is smooth and the jumps are bounded at 2×. Once k exceeds the number of teeth, bins land on binade edges and the cost falls quickly (0.82 bits at k = 16, 0.30 at k = 64). The theorem's monotone-mixture framing is the wrong tool for IEEE floats.

## Check 3: the bound is carried by one bin

For integer data with a tail, the paper's own example is 64-bit, s = 1, k = 256, which gives a bound of 3·64/254 = **0.756** bits. I measured three distributions at scale 2²⁰ with 2M samples:

| distribution | pco excess, k = 256 | idealized eq. (1), k = 256 | share in last bin |
|---|---|---|---|
| geometric | 0.103 | 0.0070 | 97% |
| Lomax α = 3 | 0.145 | 0.0156 | 97% |
| Lomax α = 1 | 0.261 | 0.0402 | 98% |

"Idealized" is the proof's cost model (fractional offset bits, no metadata, perfect entropy coding), evaluated on equal-mass bins against the true density, with the last bin ending at the 1 − 1/N quantile.

**The O(1/k) rate is real, and the tail causes it.** Across k = 16…4096, k·excess stays between 1.3 and 2.2 for the geometric and between 6.3 and 14.3 for Lomax α = 1. That is 1/k with a slowly drifting constant. A smooth compact density would converge at 1/k². Here the last bin holds 1/k of the mass spread over a width set by the tail, so its own cost is Θ(1/k), and it carries 97–98% of the total. The proof reaches the same O(1/k) through its "shallow bin" term, but the constant is 19–108× loose.

**Real Pco is 6–15× above the idealized model.** The geometric's 0.103 bits against 0.007 means about 0.096 bits/number go to costs the theorem leaves out: offset ceilings, tANS weight quantization, bin metadata, and DP merges that trade bins for header bytes. In practice, convergence is limited by those engineering costs, not by binning theory.

## Check 4: FloatMult pays for multiplying

Cent prices are the paper's FloatMult example, and they show the largest gap in my table: 0.62 bits. The source explains it. `pco/src/mode/float_mult.rs` splits with `mult = (num * inv_base).round()` and joins with:

```rust
let unadjusted = F::int_float_from_latent(mult) * base;   // base = 1/100 as a float
// dst = unadjusted + adj ULPs
```

`0.01` is not exactly representable, so `mult * 0.01` often misses the correctly rounded `mult / 100`. The `adj` latent records the miss:

```python
p = np.round(np.exp(rng.normal(3, 1, N)), 2)       # prices like 23.47
q = np.round(p * 100)
adj = p.view(np.int64) - (q * 0.01).view(np.int64)
# adj ∈ {-1: 13.5%, 0: 86.5%}  ->  H(adj) = 0.571 bits
# (q / 100 == p) for 100% of values
```

The secondary latent's entropy is **0.571 bits, 92% of the 0.62-bit gap**. That information is redundant, because `adj` is a deterministic function of `mult`. A decoder that divided by the stored integer reciprocal (`inv_base = 100`) would get `adj ≡ 0` for every decimal-rounded value. The fix changes the format and puts a division on the decode path, but 0.57 of 13.6 bits is about 4% of the file.

Two smaller results checked out. IntMult's detector takes GCDs of differences within random triples; with all values congruent mod m, the GCD is exactly m with probability 6/π² = 0.608 (measured 0.607), and 0.9³·6/π² = 0.443 at 90% congruent (measured 0.444). Byte shuffling, Blosc2's trick, *halved* Zstd's ratio on the prices (3.49× to 1.70×). This fits the paper's argument that byte-level transforms have no notion of numeric distance.

## What to take away

- **Binning is very close to optimal for i.i.d. numeric data.** Pco comes within 0.04–0.1 bits of entropy on timestamps, bf16-in-f32 and float normals. Zstd at level 19 trails by 1.1–2.2× in ratio. If your columns are numeric and cold, Pco deserves a benchmark.
- **Theorem 1 gets the rate right for the wrong reasons on floats.** Use it as an order-of-growth statement, not as an error bar. On IEEE latents the honest s makes it vacuous. On tailed integers one bin carries the whole constant.
- **The remaining loss is engineering:** offset ceilings, tANS quantization and metadata, plus, on decimal floats, a redundant ULP-correction latent.

Setup: pco 1.1.0 Python bindings, Python 3.14 `compression.zstd`, 1–2M synthetic rows, entropies exact per binade or in closed form.
