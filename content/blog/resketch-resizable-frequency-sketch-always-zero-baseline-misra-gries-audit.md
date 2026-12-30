---
title: "The Sketch That Always Answers Zero: Auditing a Resizable Frequency Counter"
date: 2026-12-30
tags: ["sketches", "streaming", "algorithms", "benchmarking", "databases"]
excerpt: "ReSketch, a SIGMOD 2027 paper, can grow, shrink, merge and split a frequency sketch. Most of its error scores sit near 1.0, which is what you get by always answering zero. I ran the authors' code: it holds 2.6× its stated memory, and a table based on a 1982 algorithm does the same operations with less error on the top 1% of keys."
---

# The Sketch That Always Answers Zero: Auditing a Resizable Frequency Counter

A frequency sketch answers "how many times have I seen this key?" using far less memory than one counter per key. The classic one, Count-Min, has a fixed size. You can't grow it when traffic spikes, or split it when a new worker joins.

ReSketch (Ngo, Hilgendorf and Papatriantafilou, arXiv 2612.44582, SIGMOD 2027) can do both. It can also merge sketches of different sizes. The paper reports "orders of magnitude better accuracy" than the alternatives.

The resizing works. The accuracy claim depends on a metric that rewards giving up.

## How it works

Count-Min hashes each key to one counter per row. A counter only stores a total, so if you split it in two, you can't tell which half each count belongs to.

ReSketch replaces each counter with a small sample of the key hashes that landed there, held in a KLL quantile sketch. Each bucket covers a range of hash values. To split a bucket, you divide its sample at the new boundary. To estimate a key's count, you add up the weights of its samples in each row, then take the median across rows.

## What a score of 1.0 means

The paper measures average relative error: `|true − estimate| / true`, averaged over all keys. Here are some of its scores along a pipeline that resizes, merges and splits:

| Step | Elastic Sketch | ReSketch |
|---|---|---|
| Start, 256 KiB | 1.835 | 0.982 |
| Shrink to 192 KiB | 9.057 | 0.998 |
| Merge to 512 KiB | 56.352 | 0.993 |
| Split, larger part | – | 1.000 |
| Split, smaller part | – | 1.002 |

Now take a "sketch" that uses no memory and always answers 0. Its error on every key is `|true − 0| / true`, which is exactly **1.0**.

So ReSketch roughly ties with answering zero. Count-Min can only guess too high, and guessing 100 for a key seen once costs 99 points. Guessing too low never costs more than 1.

In my runs, ReSketch returned 0 for 98% of keys outside the top 10%, because their samples had been thrown away.

This also weakens the merge and split results. The paper shows merged sketches scoring about the same as ones built directly. Outside the top 1% of keys, two sketches that always answer zero would too.

## Where it does know something

The top 1% of keys is a different story. In the raw results the authors published, to their credit, ReSketch clearly beats zero there: 0.523 on the CAIDA network trace at 512 KiB. Merging costs only 3 to 5% extra error in that group, so the resizing idea holds up.

The same files contain Count-Min results that the paper's sensitivity figure omits:

| Top 1% error, authors' data | Count-Min | ReSketch |
|---|---|---|
| CAIDA, 512 KiB | **0.491** | 0.523 |
| CAIDA, 1 MiB | **0.184** | 0.340 |
| Data center trace, 512 KiB | 0.500 | **0.403** |
| Data center trace, 1 MiB | **0.190** | 0.242 |

Plain Count-Min wins three of these four.

## The memory is undercounted

The code assumes each bucket holds at most `3k` hashes, or 30 at the paper's setting of `k = 10`. That comes from a geometric series: each level of the sample is two-thirds the size of the one above.

But the KLL library it uses never lets a level shrink below 8 slots. With around ten levels, a small `k` goes well past 30. I counted the hashes in the authors' code after 20 million items:

- **Budget:** 512 KiB
- **Hashes actually held:** about 1,335 KiB, or 78 per bucket

This also affects how the paper chose `k`. It picked 10 as the most accurate setting, but the undercount is largest when `k` is small. I compared settings at the same stated budget, then at similar real memory:

| `k` | Top 1% error, 512 KiB stated | Top 1% error, 1,240–1,335 KiB held |
|---|---|---|
| 10 | **0.67** | 0.68 |
| 30 | 0.80 | 0.62 |
| 90 | 0.83 | **0.58** |

With real memory held equal, the ranking flips.

## A simpler design with the same features

Splitting is hard for Count-Min because its counters don't know their keys. ReSketch fixes that by storing key hashes. At that point, you could just keep a table of keys and counts.

That's the Misra-Gries algorithm from 1982. When the table fills up, subtract the same amount from every count, drop whatever reaches zero, and remember the total subtracted. The paper mentions it as mergeable, but doesn't compare against it. Growing, shrinking, merging and splitting take a few lines each:

```python
from collections import Counter

class Tally:
    def __init__(self, cap, counts=(), missed=0):
        self.cap, self.missed = cap, missed
        self.counts = Counter(counts)
        self._trim(cap)

    def _trim(self, keep):
        if len(self.counts) > keep:
            cut = sorted(self.counts.values(), reverse=True)[keep]
            self.missed += cut
            self.counts = Counter({k: c - cut
                for k, c in self.counts.items() if c > cut})

    def add(self, key):
        self.counts[key] += 1
        if len(self.counts) > self.cap:
            self._trim(self.cap // 2)

    def bounds(self, key):          # the true count is always in here
        c = self.counts[key] if key in self.counts else 0
        return c, c + self.missed

    def resize(self, cap):
        return Tally(cap, self.counts, self.missed)

    def merge(self, other, cap):
        return Tally(cap, self.counts + other.counts,
                     self.missed + other.missed)

    def split(self, goes_left, cap_l, cap_r):
        l = {k: c for k, c in self.counts.items() if goes_left(k)}
        r = {k: c for k, c in self.counts.items() if not goes_left(k)}
        return Tally(cap_l, l, self.missed), Tally(cap_r, r, self.missed)
```

It also gives you something ReSketch doesn't: a guaranteed range for every key.

## Results

I wrote a C++ version with 32-bit key hashes and 8 bytes per slot, counting empty slots toward the budget. I ran it against the authors' ReSketch code with a 512 KiB budget. The CAIDA trace needs an account, so I used synthetic data with a similar skew: 20 million items, about 1 million distinct keys, Zipf 0.85, five seeds. It turned out harder than CAIDA for both Count-Min and ReSketch.

| | Top 1% | 1–10% | Other 90% | Top 1%, average miss |
|---|---|---|---|---|
| Always zero | 1.000 | 1.000 | 1.000 | 878 |
| Count-Min, 8 rows | 1.862 | 14.19 | 126.4 | 590 |
| Count-Min, 4 rows | 0.833 | 6.72 | 61.8 | 266 |
| ReSketch (really 1,335 KiB) | 0.675 | 1.001 | 1.014 | 264 |
| Table, low estimate | 0.737 | 0.999 | 1.000 | 251 |
| Table, high estimate | **0.269** | 1.088 | 1.070 | **55** |

The high estimate is `count + missed` for keys in the table, and 0 for the rest. On the top 1%, its average miss is about a fifth of ReSketch's, using less than half the memory. Updates were at least 11 times faster in every run, on a noisy laptop.

I then ran the paper's full pipeline. The table's high estimate beat ReSketch on the top 1% at all seven stages, from 0.27 against 0.68 at best to 0.60 against 0.69 at worst. The guaranteed range held everywhere except for two or fewer keys per check, consistent with 32-bit hash collisions.

## Where the table loses

- **Rare keys.** The high estimate overshoots on them, with errors up to 2.4 in the pipeline. Nothing at this size knows much about rare keys, but the range at least tells you so.
- **Flat data or tiny tables.** With Zipf 0.5, or with a 128 KiB budget, the high estimate scored 1.12 and 1.25 on the top 1%, worse than answering zero. ReSketch scored 0.90 and 0.93.
- **Very skewed data.** At Zipf 1.5, 4-row Count-Min was the most accurate choice for rare keys.

## Takeaways

- **Add an "always zero" row to any relative-error benchmark.** If a method scores about 1.0, check how often it answers zero.
- **Report absolute error too, split by frequency.** An average over all keys mostly measures the rare ones.
- **Measure memory instead of deriving it.** A minimum size buried in a library can more than double it, and change which settings look best.
- **If your sketch has to store keys, try a plain table of counts first.** Most of what makes sketches hard to resize comes from not knowing the keys.
