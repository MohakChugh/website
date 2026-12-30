---
title: "Printing Floats in SIMD: The Slow Path Is Mostly Exact Ties, and You Can Spot Them by Counting Zeros"
date: 2026-12-30
tags: ["simd", "floating-point", "performance", "algorithms", "arm"]
excerpt: "A December 2026 paper picks the shortest decimal for several doubles at once, using only fused multiply-adds. Its weak spot is 32-bit floats stored as doubles, where up to 99.5% of numbers take the slow path. I ported the core step to NEON and found that those are all exact ties, which one integer mask test can settle. On the worst float data set, that step runs twice as fast."
---

# Printing Floats in SIMD: The Slow Path Is Mostly Exact Ties, and You Can Spot Them by Counting Zeros

When you write a double to JSON or CSV, you want the shortest decimal that reads back as the same number: `0.3`, not `0.299999999999999988898`. Fast libraries for this handle one number at a time, because the key step needs a wide integer multiply that vector units don't have.

A new paper by Oğuz Ergin, "Choosing Shortest Decimals in Vector Lanes" (arXiv 2612.43833, December 2026), avoids that multiply. The algorithm, Büke, puts a different number in each vector lane and uses only fused multiply-adds (FMAs). On arrays of 4,096 doubles it averages 2.74× the speed of the fastest existing library on an Intel performance core, and 1.65× on an efficiency core.

But it has a slow path, and some ordinary data lands there almost every time. I wanted to know why.

## The decision

Write a double as `c · 2^e`, with `c` a 53-bit integer. Scale it by a power of ten chosen from the exponent, so that `y = c · S` has 15 or 16 digits before the decimal point and `S` is between 0.1 and 1.

Every real number within `S/2` of `y` reads back as the same double. That leaves two questions:

1. **Is the nearest integer `N` within `S/2` of `y`?** If so, `N` holds the shortest digits.
2. **If not, which extra digit is closest?** Round `10 · (y − N)` to an integer.

Büke stores `S` as a sum of two doubles, so a few FMAs give `y − N` with a tiny, proven error. If either answer is too close to call, the whole group of eight numbers is redone with three doubles.

The paper proves that three doubles are always enough. I recomputed that part with exact rational arithmetic over every normal exponent, plus the lowest subnormal one, and got the same results. Values that aren't exactly on a boundary stay at least 2^-62.90 away for the first question and 2^-64.55 for the second.

## Who takes the slow path?

The paper reports the share of numbers sent to the three-double level. I rebuilt the decision step and counted too, averaging 200 random arrays per data set:

| Data | Paper | Mine | Exact ties |
|---|---|---|---|
| floats, uniform 0 to 1 | 1.9% | 1.9% | 0.3% |
| floats, log-uniform 10^-4 to 10^4 | 50.3% | 48.4% | 6.2% |
| floats, normal, σ = 100 | 94.5% | 94.5% | 13.2% |
| floats, uniform 0 to 1000 | 99.5% | 99.6% | 41.7% |

"Floats" here means 32-bit values stored as doubles, which is what you get when single-precision data passes through Python or JavaScript.

The last column is the interesting one. These numbers aren't *nearly* on a boundary. They're exactly on it, so extra precision can't separate them from it. Two rules then multiply the damage. One tie sends its whole group of eight to the slow path, and if more than half the groups in a block of 64 are flagged, the next 15 blocks go straight there too. That's how 13% becomes 94%.

## Why floats tie

Take 512 + 2^-14, a valid 32-bit float:

```text
exact value:   512.00006103515625
shortest:      512.0000610351562
```

A number with `F` binary digits after the point has exactly `F` decimal digits after the point, and the last one is always 5. For doubles between 512 and 1024, the algorithm keeps at most 13 decimals. This value has 14, so the only digit dropped is that final 5. That's a perfect tie, and the rule is to round to even.

So a digit tie happens exactly when the number has **one more binary place than the decimals being kept**. For a random float, the odds depend only on its size:

| Range | Chance of a tie |
|---|---|
| 1 to 2 | 0.8% |
| 32 to 128 | 12.5% |
| 128 to 256 | 25% |
| 256 to 1024 | 50% |
| 1024 and up | 0% |

Above 1024, floats don't have enough binary places left to tie.

## The shortcut

"Has exactly this many binary places" is a question about trailing zeros in `c`. With `k = floor(e · log10(2))`, a digit tie means `c` has exactly `k − e − 1` trailing zero bits. One mask per exponent is enough to test that:

```cpp
// m = (2 << j) - 1, where j = k - e - 1 is the required
// number of trailing zeros. If the exponent can't tie, m = ~0,
// which never matches because c < 2^53.
bool tie = (c & m) == m - (m >> 1);

// On a tie, 10*d is exactly halfway between two integers.
// This picks the even one, with plenty of room for error:
double t = 2 * rint(5 * d);
```

I compared this rule with exact tie counts for every exponent, and there were no mismatches.

The test only has to run when a group is already flagged as too close to call, so data without ties skips it. It also needs the first question to be settled. It always is: on a digit tie, `y` is at least 2^-9.98 from the accept boundary, and the two-double error is below 2^-52.

With the test in place, the share of numbers needing three doubles fell to **0%** in all four float data sets.

## The one number that broke it

My first version failed on a single value: 2^-24.

Powers of two are lopsided, because the next double down is only half as far away as the next one up. For 2^-24, the even choice is `5.960464477539062e-08`, which falls outside the shorter side and reads back as a different number. The right answer is the odd one, `5.960464477539063e-08`.

The fix is to leave out exponents that need 52 trailing zeros, since only a power of two can have that many. After that, every variant agreed with `std::to_chars` on 25.4 million doubles. That set included thousands of ties for each exponent that can have them, and the neighbours of every power of two. As in the paper, some powers of two still go to the library.

## What it costs on ARM

The paper leaves a NEON version as future work, so I wrote one for the decision step only. These are median cycles per number on an Apple M3 Pro **efficiency** core, the only kind my job was allowed to run on:

| Data | Scalar integer | Scalar + tie test | Two-level, as in the paper | Two-level + tie test |
|---|---|---|---|---|
| doubles, uniform 0 to 1 | 13.8 | 16.2 | 14.0 | **13.5** |
| floats, log-uniform | 15.6 | 16.2 | 25.4 | **14.7** |
| floats, normal, σ = 100 | 17.8 | **16.2** | 34.6 | 16.5 |
| floats, uniform 0 to 1000 | 27.0 | **16.2** | 35.4 | 17.6 |

I take two things from this:

- **The tie test removes most of the slow-path cost.** On the worst float set, the decision step goes from 35.4 to 17.6 cycles.
- **The FMA trick alone gains nothing here.** On doubles without ties, NEON and scalar code are level. NEON has two lanes where AVX2 has four, and ARM gets the high half of a 64-bit product in one instruction.

This isn't a full float printer, and I haven't run Büke itself. In the paper, floats from 0 to 1000 take 7.23 ns on the Intel efficiency core, slightly slower than the best library at 7.00 ns. Data that mostly avoids the slow path takes 4.98 ns. I'd expect the tie test to close much of that gap, but someone needs to measure it.

## What it doesn't fix

Integers between 10^16 and 10^18 stored as doubles also hit the slow path about 98% of the time. Those are ties on the *first* question, and they depend on divisibility by a power of five, so counting zeros doesn't help.

## Takeaways

- **If you print float data as doubles, expect ties.** Values between 128 and 1024 are the worst case. If you still have the 32-bit values, print those instead. The text is shorter.
- **When a fast path falls back, check whether the hard cases are close or exactly equal.** Close cases need more precision. Exact ones often have a simple integer test.
- **Test powers of two separately.** They break the symmetry that most float shortcuts rely on.
