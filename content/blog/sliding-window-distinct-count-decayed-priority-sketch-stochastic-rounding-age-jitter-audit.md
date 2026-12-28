---
title: "Counting Distinct Users in the Last Hour: A New Sketch Forgets Where the Hour Ends"
date: 2026-12-29
tags: ["streaming", "sketches", "cardinality-estimation", "quantization", "simulation"]
excerpt: "A December 2026 paper counts distinct items over any sliding or decaying time window with one 18.5 KB sketch and no timestamps. The core idea holds up. The 10-bit compression has a problem the paper calls negligible: re-rounding ages on every update blurs a one-hour window by about 6 minutes, and a burst from 63 minutes ago can more than double the count. Rounding once instead fixes it, at the same size."
---

# Counting Distinct Users in the Last Hour: A New Sketch Forgets Where the Hour Ends

"How many distinct IPs hit us in the last hour?" is much harder than "how many distinct IPs ever?" HyperLogLog answers the second in a few kilobytes by keeping only maximums. But a maximum can't expire: when it ages out, you no longer know what the runner-up was.

*Many Cardinalities, One Sketch* (arXiv 2612.33105, December 2026), from a team at Feedzai, offers a neat way out. One small structure answers sliding windows, linear decay and exponential decay, and it stores no timestamps.

I simulated it. The main idea works as claimed. The compression step doesn't, and fixing it makes it simpler.

## The idea

Hash each item to a number `h` between 0 and 1. Give it a weight that starts at 1 and decays with age, `w = e^(−λ·age)`. Its priority is `w / h`. Keep the `k+1` items with the highest priority, and call the lowest of those priorities `θ`.

- **Seeing an item again** resets its weight to 1. Its hash is the same, so duplicates never count twice.
- **Old items leave by themselves** as newer ones outrank them.
- **Age is recoverable** from the weight: `age = −ln(w)/λ`.

An item survives with probability `min(1, w/θ)`. So to count a window, take each kept item whose age falls inside it and add up `1 / min(1, w/θ)`.

Because everything shrinks at the same rate, **the ranking of two items never changes** unless one is seen again. That matters later.

With exact weights, my simulation agrees with the paper. At `k = 2048` and about 26,300 distinct items per window, bias was −0.1%, within noise. The typical error was 3.2% over 110 runs, against a predicted 2.7%.

## Where the bits go

Exact weights cost 4 bytes each. The paper stores 10 bits instead, as one of 1,024 levels spaced by a constant ratio. That cuts the sketch from 24 KB to 18.5 KB.

Each time the sketch accepts an arrival, it decays *every* stored weight and rounds each one randomly up or down to a level, so that the average stays correct. The paper bounds the resulting noise by `N·ε²`, where `N` is the number of updates and `ε` is half the level spacing. For sliding windows, it says the jitter in recovered age is proportional to `ε` and "negligible".

That isn't what happens. A sketch this size accepts roughly 3,260 arrivals per window, so each weight is re-rounded thousands of times. Each rounding is a coin flip: drop one level, or stay. Rounding more often makes each flip less likely to drop, so the expected number of drops stays the same. The number of drops behaves like a Poisson count, which gives:

    age jitter / window ≈ √(g / λW)      g = ln(level ratio)

That depends on the **square root** of the level spacing, and not on `N` at all. Simulating one item for exactly one window:

| Updates | Age jitter, 10-bit | Relative weight error | Paper's bound on it |
|---|---|---|---|
| 100 | 3.6% of window | 5.8% | 9% |
| 1,000 | 10.2% | 16% | 28% |
| 3,264 | 10.6% | 17% | 51% |
| 30,000 | 10.7% | 17% | 156% |

The formula predicts 10.6%. The paper's bound is valid but uninformative. The jitter it calls negligible is **about 6 minutes on a one-hour window**, or 13 minutes with 8-bit weights.

## Steady traffic hides it

If arrivals are steady, about as many items wrongly leave the window as wrongly stay, and the errors mostly cancel. The paper's accuracy tables average over whole runs, so a blurred edge is hard to see.

Bursts expose it. I ran background traffic of 10,000 distinct items per hour, then added 50,000 new ones within 36 seconds, and asked for the one-hour count as the burst aged out:

| Burst age | Exact weights | Paper, 10-bit | Paper, 8-bit |
|---|---|---|---|
| 48 min | +0.1% | −3.3% | −28% |
| 54 min | +0.1% | −14% | −41% |
| 57 min | +0.2% | −27% | −48% |
| 63 min | +0.4% | **+133%** | +125% |
| 66 min | 0.0% | +63% | +91% |
| 72 min | −0.2% | +7% | +41% |

(Average error over 90 runs.)

For a fraud or abuse rule such as "more than 20,000 distinct cards in the last hour", the alert would keep firing after the burst had left the window.

## A second problem: bias

Blur explains the 54-minute row, but too few items cross the edge at 48 minutes to explain all of −3.3%. Steady traffic also came out low: −1.5% with 10 bits and −7.8% with 8 bits.

The paper argues that quantized priorities stay unbiased because each rounding is right on average. That covers the weights, but not **eviction**. Rounding gives items a random walk, so rankings now *do* change. An item that gets a few unlucky roundings is evicted, and can't return when its luck would have turned. The estimator assumes survival depends only on today's weight, not on having stayed above the threshold all along.

To check, I built an oracle that applies the same rounding but never evicts, and picks its top `k` only at query time. I used exponential decay, which needs no age recovery and so has no window edge to blur:

| `k = 256`, exponential decay | Real sketch | Never evicts |
|---|---|---|
| 10-bit | −0.9% ± 0.1 | +0.2% ± 0.1 |
| 8-bit | −4.2% ± 0.3 | +0.3% ± 0.2 |

(± is one standard error.) Eviction accounts for the bias.

The paper's tables hint at this too. In all five of its high-cardinality workloads, the 10-bit version reads 0.4 to 0.8 points below the floating-point one. Each gap is well inside its error bars.

This bias barely changed as I varied `k` from 256 to 2,048, while random error shrinks with memory. By about `k = 7,500` the two are equal, and beyond that extra memory buys little.

## The fix: round once

Since exact decay never changes the ranking, there is no reason to keep rewriting weights. All you need is *when* each item last arrived, rounded once to a tick of the same size as a level:

```python
import math

class TickSketch:
    def __init__(self, k, window, levels=1024):
        self.k = k
        self.lam = 1.5936 / window
        self.tick = -math.log(1e-8) / (levels - 2) / self.lam
        self.epoch = {}                      # hash in (0,1) -> arrival tick

    def _rank(self, u):                      # log priority; order never changes
        return self.lam * self.tick * self.epoch[u] - math.log(u)

    def add(self, u, t):
        self.epoch[u] = int(t // self.tick)  # new item or refreshed duplicate
        if len(self.epoch) > self.k + 1:
            del self.epoch[min(self.epoch, key=self._rank)]

    def estimate(self, t, kernel):
        items, theta = dict(self.epoch), -math.inf
        if len(items) > self.k:              # full: lowest rank is the threshold
            low = min(items, key=self._rank)
            theta = self._rank(low)
            del items[low]
        total = 0.0
        for e in items.values():
            age = max(0.0, t - (e + 0.5) * self.tick)
            keep_prob = math.exp(min(0.0, self.lam * self.tick * e - theta))
            total += kernel(age) / keep_prob
        return total
```

This version favors clarity over speed. In the paper's array layout, you'd keep the 10-bit levels but subtract 1 from all of them once per tick, with no random numbers.

The result is still unbiased, because the rounded weight depends only on arrival time, never on the hash. The only error left is at most half a tick of age: about 20 seconds on a one-hour window.

| `k = 2048` | Paper, 10-bit | Tick, 10-bit | Tick, 8-bit |
|---|---|---|---|
| Steady bias | −1.5% | −0.1% | −0.1% |
| Burst at 57 min | −27% | +0.1% | +0.2% |
| Burst at 63 min | +133% | +0.3% | +0.4% |
| Weight writes per run | 54 million | 1.2 million | 0.3 million |

Even the 8-bit version beats the paper's 10-bit one here, though its tick is 2.7 minutes, so a burst that lands within a tick of the edge can be counted on the wrong side.

This is, of course, a timestamp. A log-spaced decaying weight always was one, in a form that picked up noise each time it was touched.

## Before you use this

- **My test follows the published pseudocode.** The paper's artifact repository returned a 404 when I checked, so the authors' binary may behave differently. The printed fast-path test also seems to be missing a division by the stored hash, which I restored.
- **I didn't measure speed.** Finding the new minimum still scans the array.
- **One sketch doesn't cover every window.** Tuned for one hour, its predicted error is 1.1× higher at 30 minutes, 1.2× at 2 hours, 2.1× at 6 minutes and 5.4× at 5 hours.
- **Smooth decay suffers less.** Linear decay showed a 13% error at worst with 10-bit weights in the burst test, not 133%.

The lesson applies beyond sketches. If you repeatedly round a decaying value, "unbiased at every step" protects its average and nothing else. Anything that takes its logarithm or discards it by rank will see the noise. When you can, store the event and compute the decay when you read it.
