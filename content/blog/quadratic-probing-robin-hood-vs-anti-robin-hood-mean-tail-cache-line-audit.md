---
title: "The Fall of Robin Hood, Audited: Anti-Robin Hood Wins the Mean and Loses p99.9 by 5×"
date: 2026-12-27
tags: [hash-tables, data-structures, performance, algorithms, quadratic-probing]
excerpt: "A July 2026 paper proves that, for smoothed quadratic probing, Robin Hood ordering costs Θ(ε^-1/2) per query while the reverse ordering costs Θ(log 1/ε). It has no experiments, so I ran them on ordinary triangular probing with 16.8M slots. The scaling shows up. But at 7/8 full the gap is 7% on the mean, while anti-Robin Hood's p99.9 is 47 probes against 9. Robin Hood also touches fewer cache lines until about 98% full, and it was faster in my timings. Both orderings come down to one integer comparison."
---

Quadratic probing is everywhere, and almost nothing is proven about it. [Quadratic Probing Revisited: Smoothed Analysis and the Fall of Robin Hood](https://arxiv.org/abs/2607.13247) (July 2026) makes progress by studying close relatives with randomized offsets. The result is surprising: Robin Hood ordering, the standard trick for evening out probe lengths, makes the average query asymptotically *worse*. Doing the opposite fixes it.

The paper is pure theory. I wanted to know whether the effect appears with the plain triangular offsets people actually use, and at what load factor it starts to matter.

## Three ways to settle a collision

Write the load factor as `1 − ε`. When key `x` probes a slot held by `y`, there are three policies:

- **First come, first served (FCFS):** `y` stays.
- **Robin Hood (RH):** whichever key has travelled further takes the slot.
- **Anti-Robin Hood (ARH):** whichever key has travelled *less* takes the slot. The poor get poorer.

Both orderings let a search for a missing key stop early: once you reach a slot whose occupant you would have evicted, your key can't be further along. FCFS has to continue to an empty slot.

The paper proves these expected query times for its randomized quadratic variants:

| Ordering | Query | Amortized insert |
|---|---|---|
| Robin Hood | Θ(ε^-1/2) | Θ(ε^-3/2) |
| Anti-Robin Hood | Θ(log 1/ε) | Θ(1/ε) |

The intuition is that Robin Hood keeps every key fairly close to home, and that rebuilds some of the local clustering quadratic probing was meant to break up.

## Both orderings are one comparison

Pack the probe index above the key in a 64-bit slot, and let the empty slot be all ones. Anti-Robin Hood then becomes "the smaller word wins":

```c
#define ONE   (1ULL << 48)          // probe index: top 16 bits
#define KEY   (ONE - 1)             // key: low 48 bits
#define EMPTY (~0ULL)

void insert(uint64_t *T, uint64_t mask, uint64_t key) {
    uint64_t me = key;              // probe index 0
    for (;;) {
        uint64_t i = me >> 48;
        uint64_t q = (home(me & KEY) + i * (i + 1) / 2) & mask;
        uint64_t t = T[q];
        if (me < t) {               // I win the slot, or it is empty
            T[q] = me;
            if (t == EMPTY) return;
            me = t;                 // carry the loser onward
        }
        me += ONE;                  // next probe
    }
}

int find(const uint64_t *T, uint64_t mask, uint64_t key) {
    uint64_t me = key, i = 0, q = home(key) & mask;
    while (T[q] < me) { me += ONE; q = (q + ++i) & mask; }
    return T[q] == me;
}
```

For Robin Hood, store the index counting down from 65534 and subtract `ONE` instead. The rest is unchanged. (`home` must take its bits from a well-mixed key, inserts must be of new keys, and the table must never fill up.)

Because each slot simply keeps a minimum, the final layout doesn't depend on insertion order. The paper proves this for both orderings. I checked it for the ARH version on 200 shuffled tables, and every layout was identical.

## The scaling is real

I used 2^24 slots, triangular offsets and random keys. As a sanity check, linear probing (2^23 slots) with Robin Hood gave 1.50, 2.50, 4.50 and 8.49 mean probes at ε = 1/2, 1/4, 1/8 and 1/16. Knuth's formula ½(1 + 1/ε) predicts 1.5, 2.5, 4.5 and 8.5.

Mean probes with quadratic probing:

| Load | FCFS hit | FCFS miss | RH (hit or miss) | ARH (hit or miss) |
|---|---|---|---|---|
| 1/2 | 1.43 | 2.16 | 1.45 | 1.44 |
| 7/8 | 2.65 | 9.64 | 2.97 | 2.77 |
| 15/16 | 3.37 | 19.6 | 4.10 | 3.59 |
| 63/64 | 4.95 | 79.6 | 7.66 | 5.41 |
| 255/256 | 6.63 | 322 | 14.95 | 7.34 |

Each time ε halves near the bottom of the table, RH grows by a factor of 1.40, close to the √2 that ε^-1/2 implies. ARH adds a constant 0.97 probes. The theorems don't cover this fixed triangular sequence, but it behaves just as they would suggest.

Insertion follows from the same numbers. Every insertion probe advances exactly one key by one step, so total insertion work equals the sum of all stored probe lengths. RH's worse mean *is* its worse build cost: growing from 31/32 to 63/64 full took 134 probes per insert under RH and 63 under ARH.

Two details temper the headline:

- **At 7/8 full, the gap is 7%.** That is a common maximum load, and the asymptotics have barely started.
- **For hits alone, FCFS beats both.** Reordering pays only on misses, where it pays enormously.

## The part the mean hides

Here is the 99.9th percentile for hits:

| Load | FCFS | RH | ARH |
|---|---|---|---|
| 7/8 | 33 | **9** | 47 |
| 15/16 | 58 | **12** | 87 |
| 63/64 | 161 | **22** | 249 |
| 255/256 | 382 | **40** | 576 |

At 7/8 full, anti-Robin Hood saves 0.2 probes on average and costs 38 at p99.9. Its worst key at 1023/1024 full needed 11,680 probes. Robin Hood's needed 76.

This isn't an accident of the simulation. The paper's own lower-bound proof (Theorem 5.4) shows that under ARH with shared offsets, the chance of needing more than `j` probes is at least `1/(12j)`, up to `j ≈ 1/(12ε)`. I measured the constant at 1023/1024 full, and it is much larger: `j · P(probes > j)` sits between 1.1 and 1.3 for every power of two from 16 to 512.

A `1/j` tail is exactly what produces a logarithmic mean. Summing `1/j` up to about `1/ε` gives `log 1/ε`, with each doubling of `j` contributing equally. So the good average is *made of* a heavy tail. Robin Hood trades a larger mean for a distribution that barely has one.

## Probes aren't cache lines

Robin Hood's clustering is bad for probe counts and good for locality. With 8-byte slots and 64-byte lines, the mean lines touched per hit (2^23 slots; misses match) are:

| Load | RH + linear | RH + quadratic | ARH + quadratic |
|---|---|---|---|
| 7/8 | **1.44** | 1.53 | 2.05 |
| 15/16 | **1.94** | 2.08 | 2.79 |
| 31/32 | **2.93** | 3.08 | 3.66 |
| 63/64 | 4.98 | 4.82 | **4.57** |

Anti-Robin Hood catches up only at around 98% full. Until about 97%, even linear probing with Robin Hood beats it. Larger slots would shift this in ARH's favour, since fewer neighbours share a line.

I also timed dependent lookups on an M3 Pro with a 128 MB table. The figures are nanoseconds per miss: the lower quartile of 61 interleaved samples, averaged over two runs. The laptop wasn't idle, so ignore small differences.

| Load | FCFS | RH + quadratic | ARH + quadratic |
|---|---|---|---|
| 7/8 | 276 | 209 | 223 |
| 15/16 | 451 | 205 | 236 |
| 31/32 | 831 | 195 | 247 |
| 63/64 | 1707 | 206 | 258 |

At 63/64 full, RH does 42% more probes than ARH and is still about 20% faster. I haven't isolated why. Nearby probes being friendlier to prefetching and address translation is my guess.

## What about Swiss tables?

They probe quadratically over *groups* and use FCFS. Simulating 16-slot groups at 7/8 full, a hit examines 1.11 groups and a miss 2.12. At 15/16, a miss needs 4.0. Grouping solves the same problem by making a full neighbourhood unlikely, without storing any priority. That works because these tables resize before ε gets small.

## What I'd take from this

- **Mostly hits, moderate load:** leave keys where they land. Neither ordering improves a successful lookup's mean.
- **Many misses above 90% full:** use an ordering. Going from 80 probes to under 8 dwarfs the choice between the two.
- **Choosing between them:** default to Robin Hood. It has the better tail, better locality below about 98% full, and the better timings here. Choose anti-Robin Hood when each probe is an independent, equally expensive access, mean cost is all that matters, or build cost at extreme load dominates.

I didn't measure deletions, which need extra care under either ordering, and all of this assumes well-mixed hashes.

The theorem is right, and the ordering it favours really is asymptotically better on average. But Robin Hood was never mainly about the average. It was about keeping any single key from being unlucky, and on that measure it hasn't fallen at all.
