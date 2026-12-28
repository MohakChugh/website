---
title: "Predicting LRU Hit Rates When Objects Are Huge: The Fix Needs a Variance Term"
date: 2026-12-28
tags: ["caching", "performance-modeling", "lru", "queueing-theory", "simulation"]
excerpt: "The standard formula for LRU hit rates gives every object the same lifetime in cache. A December 2026 note by the formula's original author says big objects should get shorter ones, but reports no measurements. I ran them. The full correction is nearly exact for one big object among small ones. Its closed-form shortcut can be worse than the formula it corrects. And when most objects are big, the correction just swaps an overestimate for an underestimate, until you add variance."
---

# Predicting LRU Hit Rates When Objects Are Huge: The Fix Needs a Variance Term

You can predict an LRU cache's hit rate without replaying a trace. Given each object's request rate, find one number `T`, the time an untouched object survives before eviction. An object requested at rate λ then hits with probability 1 − e^(−λT).

This is the **Che approximation**, and it is remarkably accurate when objects are small. It also gives every object the same `T`. That can't be right for a model checkpoint or container image that fills half the cache, because far less new data is needed to push it out.

*A Note on Characteristic Time Approximations for LRU Caching with Variable-Size Objects* (arXiv 2612.37871, December 2026), whose lead author is Hao Che himself, proposes a per-object lifetime. It contains no simulations or numerical examples, so I tested it.

## Three formulas

Requests are independent and Poisson. Object n has size sₙ and rate λₙ, and the cache holds C bytes.

**Classic.** `T` is when the expected volume of distinct data requested reaches C:

    Σᵢ sᵢ (1 − e^(−λᵢT)) = C

**Per-object.** Object n already occupies sₙ, so only C − sₙ bytes of *other* data must arrive:

    Σᵢ≠ₙ sᵢ (1 − e^(−λᵢτₙ)) = C − sₙ

**Shortcut.** The note simplifies this to a closed form:

    τₙ ≈ T · (1 − sₙ/C)

## The underlying rule is exact

The note calls its balance equation an approximation, "not an exact sample-path identity". That is true of the equation, which uses averages. But the rule beneath it is exact for plain LRU that evicts from the tail until the new object fits:

> Object n is in the cache if and only if the distinct bytes requested since its last use, plus sₙ, are at most C.

If n is still cached, so is everything used more recently. When a miss forces eviction, n goes exactly when those newer bytes plus sₙ exceed C. When a request is a hit, everything already fits. This is the classic stack-distance argument, measured in bytes.

I replayed 30,000 requests through a real LRU and through this rule, with sizes up to 60% of the cache. There were no mismatches. So every error below comes from one step: replacing a random number of newer bytes with its average.

My simulator also agrees with an exact calculation on a 40-object cache to within 0.0006 on every object.

## One big object among small ones

First, 20,000 equal small objects with Zipf(0.9) popularity, in a cache that holds 2,000 of them. I added one large object, popular enough to be requested three times per `T` of the original cache. Its hit rate:

| Object size / cache | Simulated | Classic | Per-object | Shortcut |
|---|---|---|---|---|
| 10% | 0.928 | 0.930 | 0.928 | 0.908 |
| 25% | 0.877 | 0.889 | 0.878 | 0.807 |
| 50% | 0.723 | 0.799 | 0.724 | **0.551** |
| 75% | 0.433 | 0.701 | 0.436 | 0.261 |
| 90% | 0.183 | 0.647 | 0.184 | 0.099 |

The per-object equation is right to within 0.003 everywhere. The classic formula is badly wrong for the largest objects, as the note argues.

But **the shortcut is worse than the classic formula up to 50%**. At half the cache, it misses by 0.17 where the classic formula misses by 0.08.

The reason is in the algebra. Add object n's own term back to both sides of the per-object equation:

    Σᵢ sᵢ (1 − e^(−λᵢτₙ)) = C − sₙ · (1 − hₙ)

The left side is now the classic sum, and the right side shows the true penalty: size multiplied by *miss* rate. A popular object that nearly always hits gets almost no penalty. The shortcut charges it in full, because its derivation assumes requests are rare for every object over its lifetime, which means hit rates near zero.

For an unpopular object (one request per two `T`), the shortcut is much better: 0.181 against a simulated 0.191 at half the cache, where the classic formula says 0.329.

## When most objects are big

The note is motivated by workloads where individual objects can exceed half the cache. In such workloads the *other* objects are often big too. So I tried caches where everything is large: Zipf(0.9) popularity, uniformly random sizes, averaged over eight random catalogs. The numbers are mean absolute error in hit rate, weighted by requests:

| Catalog | True hit rate | Classic | Per-object | Shortcut | With variance |
|---|---|---|---|---|---|
| 30 objects, 2–10% of cache | 0.744 | 0.0136 | 0.0066 | 0.0038 | **0.0007** |
| 200 objects, 2–10% | 0.334 | 0.0063 | 0.0046 | 0.0053 | **0.0009** |
| 30 objects, 5–60% | 0.201 | 0.0286 | 0.0245 | 0.0383 | **0.0046** |
| 200 objects, 5–60% | 0.080 | 0.0117 | 0.0138 | 0.0176 | **0.0017** |

In the 5–60% rows, the per-object equation is barely better than the classic formula, or slightly worse. The error has changed sign. With 30 objects, the classic formula overestimates the overall hit rate by 0.027 and the per-object equation underestimates it by 0.025.

Occupancy shows the same split. That cache is really 79% full on average, since evicting a big object leaves a gap. The classic formula assumes 100%. The per-object equation implies 65%.

The missing piece is randomness. With thousands of small objects, the volume of newer data tracks its average closely. With a few big ones, it moves in jumps. An object can outlive its "lifetime" because the next giant happened not to arrive, or die early because it did.

## Adding variance

The last column drops the single lifetime. It asks how likely object n is to still be cached a time t after its last use, treating the newer bytes as normally distributed, then averages over when the next request comes.

The normal approximation isn't new. Fricker, Robert and Roberts derived it for equal-size objects in [their 2012 analysis](https://arxiv.org/abs/1202.3974), then simplified it away because the classic formula was accurate enough there. I count bytes instead of objects and use the note's C − sₙ limit:

```python
import numpy as np
from scipy.special import ndtr          # normal CDF

def lru_hit_ratios(size, rate, C, grid=300):
    s, lam = np.asarray(size, float), np.asarray(rate, float)
    live = s <= C                       # larger objects never enter
    b = np.where(live, s, 0.0)
    # Classic T: expected distinct bytes requested in T equals C.
    lo, hi = 0.0, 1.0 / lam.min()
    while b @ -np.expm1(-lam * hi) < C: hi *= 2
    for _ in range(80):
        T = (lo + hi) / 2
        lo, hi = (T, hi) if b @ -np.expm1(-lam * T) < C else (lo, T)
    # P(object n still cached t after its last request), averaged over t.
    edges = np.concatenate([[0], np.geomspace(T * 1e-4, T * 60, grid)])
    h = np.zeros(len(s))
    for t0, t1 in zip(edges[:-1], edges[1:]):
        p = -np.expm1(-lam * (t0 + t1) / 2)
        mean = b @ p - b * p            # newer bytes, excluding n itself
        var = (b * b) @ (p * (1 - p)) - b * b * p * (1 - p)
        z = (C - s - mean) / np.sqrt(np.maximum(var, 1e-30))
        h += (np.exp(-lam * t0) - np.exp(-lam * t1)) * ndtr(z)
    return np.where(live, h, 0.0)
```

It takes 0.3 seconds for 20,000 objects on my laptop. The code assumes the catalog is larger than the cache; otherwise everything fits and there is no `T` to find.

## When the classic formula is fine

For a CDN-like mix, much of this doesn't matter. I used 20,000 objects with lognormal sizes (σ = 2) and a cache holding 0.3% of the total bytes. The overall object hit rate was 0.2070, and the classic formula said 0.2064. The byte hit rate was 0.101 against a predicted 0.104.

The error hides in the tail. The 26 objects between half and all of the cache's size hit 0.9% of the time, and the classic formula predicted 2.4%. They were 0.13% of requests but 7% of the bytes requested.

## What to use

- **Overall hit rate, mostly small objects:** the classic formula.
- **One large object in a cache of small ones:** the per-object equation. Solve it numerically.
- **A cache that holds only a handful of objects**, such as model weights or container images: include variance.
- **The closed-form shortcut:** only for objects that rarely hit.

All of this assumes independent requests with stable popularity. Real traffic is bursty and popularity drifts, which can matter more than any correction here. If you have a trace, replay it. The formulas are for sizing a cache you haven't built yet.
