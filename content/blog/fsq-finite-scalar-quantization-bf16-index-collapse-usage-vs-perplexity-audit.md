---
title: "Finite Scalar Quantization, Audited: The Reference Index Code Collapses 64,000 Codes to 1,275 in bf16, and '≈100% Usage' Survives Correlations That Cost 40% of Perplexity"
date: 2026-12-17
tags: [quantization, tokenizers, generative-models, numerics, reproducibility]
excerpt: "FSQ replaces the VQ-VAE codebook with tanh-bounding and rounding. I ran the paper's appendix listing in numpy and torch. Its tan() shift, which should be atanh(), is harmless for every L ≥ 3: the 3rd-order Taylor terms are identical. L = 2 is broken in every variant of the design. The real hazard is codes_to_indexes. It runs in whatever dtype the activations use, and in bf16 it maps the 64,000-code [8,8,8,5,5,5] codebook onto 1,275 distinct indices. And 'codebook usage', the paper's headline metric, still reads 97% at an inter-channel correlation of 0.3, while perplexity has already fallen to 59% of the codebook."
---

Discrete image, video and audio tokenizers have mostly moved from vector quantization (VQ) to **Finite Scalar Quantization** ([Mentzer et al., ICLR 2024, arXiv 2309.15505](https://arxiv.org/abs/2309.15505)). The pitch: VQ's learned codebook, commitment loss, EMA updates, dead-code restarts and codebook splitting are workarounds FSQ doesn't need. The encoder projects to a handful of channels `d`. Each channel is squashed with `tanh` and rounded to one of `L_i` integers, so the codebook is the implicit product grid of size `∏ L_i`.

The paper's evidence is that FSQ matches VQ on MaskGIT and UViM and has no codebook parameters. A typical VQ setup with `|C| = 4096` and `d = 512` carries 2M of them. FSQ also keeps "≈100%" of its codewords in use, while VQ "starts dropping below 50% usage for codebooks larger than 2^11". In the UViM depth ablation, VQ without codebook splitting falls to 0.78% usage.

I ran the Appendix A.1 Jax listing in numpy and torch against every Table 1 configuration, checking the bounding function, the index mapping, and what the usage metric measures.

## The mechanism, in the paper's own code

```python
def bound(self, z):
    eps = 1e-3
    half_l = (self._levels_np - 1) * (1 - eps) / 2
    offset = jnp.where(self._levels_np % 2 == 1, 0.0, 0.5)
    shift = jnp.tan(offset / half_l)
    return jnp.tanh(z + shift) * half_l - offset

def quantize(self, z):
    quantized = round_ste(self.bound(z))       # z + sg(round(z) - z)
    half_width = self._levels_np // 2
    return quantized / half_width              # renormalize to [-1, 1]
```

Odd `L` is simple. `tanh` maps into `(-(L-1)/2, (L-1)/2)`, and rounding yields the `L` integers centred on zero. Even `L` can't be symmetric on an integer grid. So the code subtracts 0.5, which makes the range `{-L/2, …, L/2-1}`. It also shifts the input so that `bound(0) = 0`. The shift that does that is `atanh(offset/half_l)`. The listing uses `tan`.

Table 1 recommends `[8,6,5]`, `[8,5,5,5]`, `[7,5,5,5,5]`, `[8,8,8,6,5]` and `[8,8,8,5,5,5]` for targets of 2^8 to 2^16. The products are 240, 1000, 4375, 15360 and 64000. That's 7.91, 9.97, 12.10, 13.91 and 15.97 bits, all within 0.1 bit of the targets. The paper's one tuning rule is "use L_i ≥ 5".

## Finding 1: the tan/atanh typo is harmless, and L = 2 is broken anyway

`tan(x) = x + x³/3 + 2x⁵/15 + …` and `atanh(x) = x + x³/3 + x⁵/5 + …` agree through the cubic term. With `x = 0.5/half_l`, that gives:

| L | shift (tan) | shift (atanh) | bound(0) with tan |
|---|---|---|---|
| 4 | 0.346627 | 0.346949 | −4.3e−4 |
| 6 | 0.202918 | 0.202941 | −5.4e−5 |
| 8 | 0.143983 | 0.143987 | −1.4e−5 |

Rounding has a margin of 0.5, so an error of 1e−4 never changes a code. The bug only shows up at `L = 2`. There `offset/half_l = 0.5/0.4995 > 1`, so the correct `atanh` is NaN. The `tan` version runs, but it puts the single decision threshold at `z = −1.56`. A unit-Gaussian channel then lands on one code 94.1% of the time, which is 0.325 bits instead of 1.

[lucidrains' widely used PyTorch port](https://github.com/lucidrains/vector-quantize-pytorch) uses `atanh` with `(1 + eps)`, which gives a finite shift of about 3.8. The threshold is still pinned near the tanh tail. That's presumably why the port refuses `L = 2` unless you switch to the symmetric quantizer from [arXiv 2411.19842](https://arxiv.org/abs/2411.19842). The flaw is structural, not a typo. Putting a code centre at `z = 0` with only two codes forces the only boundary to sit at the edge of the tanh range. "L_i ≥ 5" is a performance heuristic. "L_i ≠ 2" is a correctness one.

For `L ≥ 3`, the bound is close to entropy-optimal at initialisation. A unit-Gaussian channel gets within 1–4% of `log2 L`: 2.304 of 2.322 bits at `L = 5` and 2.966 of 3.000 at `L = 8`.

## Finding 2: codes_to_indexes inherits the activation dtype, and bf16 destroys it

The transformer in stage II needs integer token ids. The listing computes them like this:

```python
def codes_to_indexes(self, zhat):
    zhat = self._scale_and_shift(zhat)      # zhat * half_width + half_width
    return (zhat * self._basis).sum(axis=-1).astype(jnp.uint32)
```

There's no `round` before the cast, and no cast to integer before the multiply-and-sum. Everything stays in the dtype `zhat` arrived in. Under mixed-precision training, that's bf16. I converted every index to a code and back, using the listing's arithmetic in each dtype:

| Table 1 config | |C| | float32 wrong | bf16 wrong | bf16 distinct ids |
|---|---|---|---|---|
| [8,6,5] | 240 | 0 | 0 | 240 |
| [8,5,5,5] | 1,000 | 0 | 494 | 507 |
| [7,5,5,5,5] | 4,375 | 0 | 3,598 | 778 |
| [8,8,8,6,5] | 15,360 | 0 | 14,352 | 1,009 |
| [8,8,8,5,5,5] | 64,000 | 0 | 62,726 | **1,275** |

The per-digit step isn't the problem. In bf16, `(k/hw)·hw + hw` survives truncation for every level up to `L = 43`. The problem is the sum. bf16 has an 8-bit significand, so integers are exact only up to 256. Past that it can represent only every 2nd, 4th, 8th… integer. Any codebook above 256 entries gets silently aliased, and adding `round()` before the cast doesn't help, because the damage happens inside the sum. A stage-II model trained on these ids would see 1,275 tokens and believe it has 64,000.

float32 passes all of Table 1. It still has two limits worth knowing:

- **Truncation instead of rounding fails at 134 of the levels from 3 to 256.** The smallest are `L = 26` and `27`, where `−7/13·13 + 13` evaluates to `5.9999995` and truncates to 5.
- **The float sum is exact only up to 2^24 codes.** That's far beyond Table 1.

The fix is two lines, and it's what the PyTorch port does. It also forces the whole quantizer into float32 under autocast.

```python
digits = self._scale_and_shift(zhat).round().astype(jnp.int32)
return (digits * self._basis.astype(jnp.int32)).sum(axis=-1)
```

With rounded integer digits and an integer basis, all five configs round-trip exactly even when `zhat` is bf16. I checked that too.

## Finding 3: "codebook usage" is the wrong metric for the claim

The paper defines usage as the fraction of codewords used at least once on the eval set. That's a threshold count, so one hit and a million hits score the same. FSQ's argument for full usage by design is about marginals: every channel spreads across its `L_i` levels. But the product codebook is only filled uniformly if the channels are also **independent**. Nothing in FSQ enforces that. VQ's learned codebook can at least put its entries where the joint density is.

I sampled 1M tokens (about 3,900 images at 16×16) from a 6-channel Gaussian with equicorrelation `ρ`. I quantised them through the paper's `bound` with `[8,8,8,5,5,5]`:

| ρ | usage | entropy (bits, max 15.97) | perplexity | tokens on top 1% of codes |
|---|---|---|---|---|
| 0.0 | 99.9% | 15.76 | 55,664 | 3.2% |
| 0.3 | 97.4% | 15.21 | 37,981 | 10.7% |
| 0.6 | 74.9% | 13.76 | 13,912 | 26.8% |
| 0.9 | 17.5% | 10.11 | 1,102 | 70.9% |

At `ρ = 0.3`, usage drops by 2.5 points. Perplexity drops by 32% from the independent case, to 59% of `|C|`. A usage plot would call that healthy. Usage only catches correlation once it's strong enough to empty whole regions of the grid. Stage II pays for entropy, not for coverage.

The paper does report a model-based "Compression Cost" alongside usage, and it correlates with usage for VQ. Its own text also hedges at the largest size: for `|C| = 2^16` it says "more than 2^15 codewords utilized". That's a floor of 51% of 64,000, not ≈100%.

The practical takeaway: when you swap VQ for FSQ, log the per-channel marginal entropy and the joint perplexity of the codes, not just usage. If the joint falls well below the sum of the marginals, the channels are correlated, and more levels won't buy bits.

## What holds up

The core result holds: a bounded, rounded, STE-trained scalar grid needs no auxiliary losses and doesn't collapse like an unregularised VQ codebook, and with `L ≥ 3` it sits within a few percent of `log2 L` per channel from step 0.

The audit narrows three claims:

1. **The bounding function.** The `tan` in the listing is a harmless typo for every recommended level. `L = 2` is unsupported by construction.
2. **The reference indexer.** It's correct only in float32. Run it under bf16 autocast and it aliases every codebook larger than 256. The fix is round, cast to int, then multiply-and-sum.
3. **"Usage by design".** It's a statement about marginals. The number that matters downstream is joint perplexity, and it can fall to 59% of the codebook while usage moves 2.5 points.

*All experiments port the Appendix A.1 listing from `jnp` to numpy/torch unchanged: float64 for thresholds and entropy, float32 vs bf16 with truncating casts for the index round-trip.*
