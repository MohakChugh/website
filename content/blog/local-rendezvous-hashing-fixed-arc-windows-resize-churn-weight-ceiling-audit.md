---
title: "Local Rendezvous Hashing, Audited: Resizes Move 1.78× the Keys, and One Changed Line Fixes It"
date: 2026-12-27
tags: [consistent-hashing, distributed-systems, load-balancing, sharding, algorithms]
excerpt: "Local Rendezvous Hashing runs a small rendezvous election among the next C nodes on a hash ring. Its balance claim reproduces, and so does zero excess churn on failures. But adding a node moves (C−1)/(C+1) extra keys per necessary one, 78% at C=8, and no node can ever get more than C times a light node's load, whatever its weight. Defining the window by distance instead of count takes the extra churn to exactly zero at equal balance. The 6× speed lead over multi-probe hashing is mostly a binary search."
---

A hash ring with 256 virtual nodes per server still leaves the busiest server well above average. [Local Rendezvous Hashing](https://arxiv.org/abs/2512.23434) (LRH, December 2025) has a neat fix that keeps the ring. Find the key's position, walk clockwise to the next C distinct nodes, score each one with `hash(key, node)`, and pick the highest.

Each gap between tokens is now shared by C nodes instead of going to one. The paper reports max/avg load falling from 1.2785 to 1.0947 at N=5000, V=256, C=8, with zero excess churn when nodes fail.

I rebuilt it in C to test two things the paper leaves open, resizes and weights, plus its speed comparison.

## The balance claim holds

The paper's scaling law says the spread of node loads should be 1/√(VC), the same as a plain ring with C times as many virtual nodes. Computing loads exactly from the gap lengths, averaged over five rings:

| C | measured CV | 1/√(VC) |
|---|---|---|
| 1 (plain ring) | 0.0621 | 0.0625 |
| 8 | 0.0221 | 0.0221 |
| 32 | 0.0111 | 0.0110 |

With 50M real keys, sampling noise adds in and I get 0.0241 at C=8. The paper has 0.0244.

One caution about the title: "Bounded Loads" is not a hard cap. It is statistical smoothing, and the paper itself claims no worst-case bound. For a guaranteed ceiling, use [consistent hashing with bounded loads](https://arxiv.org/abs/1608.01350).

## Resizes move extra keys

The zero-churn theorem covers *liveness* changes: a node dies but its tokens stay on the ring. Adding or removing a node is different, and the reason is the count C.

Suppose a new node X lands inside a key's window. The window still holds C nodes, so the farthest one, E, is pushed out. If E was the key's winner, the key has to move, and usually it moves to some old node that has nothing to do with the resize.

By symmetry, each of the C+1 nodes involved is equally likely to have the top score:

- The key moves to X with probability 1/C. That is the necessary movement.
- E was the winner *and* X doesn't win the re-election with probability (C−1) / (C(C+1)). That is needless.

So the needless-to-necessary ratio is **(C−1)/(C+1)**. The paper doesn't give this formula, but its Table 6 agrees with it: 0.760% excess on top of 0.990% for a 1% expansion, a ratio of 0.77. My measurements with 16M keys:

| C | needless / necessary, +1% nodes | (C−1)/(C+1) |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 0.326 | 0.333 |
| 8 | 0.768 | 0.778 |
| 32 | 0.920 | 0.939 |

Measured values sit slightly low because a 1% change can hit one window twice. Doubling the cluster moved 64.7% of keys when 50% was enough.

So raising C improves balance but pushes churn towards twice the minimum. In a cache tier, those extra moves are extra misses during a scale-up.

## Fix: measure the window in distance

The eviction happens only because the window is defined as "C nodes". Define it as a fixed arc of the ring instead, and a new node can join without pushing anyone out:

```c
// h = key position, i = first token at or after h
uint32_t arc_lookup(const Ring *R, uint64_t key, uint64_t h,
                    uint32_t i, uint64_t arc) {
    uint64_t best = 0;
    uint32_t win = R->tok[i].node;             // empty window: plain ring rule
    while (R->tok[i].pos - h < arc) {          // was: for (c = 0; c < C; c++)
        uint64_t s = score(key, R->tok[i].node);
        if (s >= best) { best = s; win = R->tok[i].node; }
        if (++i == R->m) i = 0;
    }
    return win;
}
```

Adding a node only adds candidates, so a key either stays put or moves to the new node. Removal is the same argument in reverse. If the window is empty, the key falls back to the next token, which has the same property. LRH's precomputed next-distinct offsets can go too, since scoring a node twice changes nothing.

Setting `arc` to cover 8 tokens on average:

| | LRH, C=8 | fixed arc, mean 8 |
|---|---|---|
| needless moves, +1% nodes | 0.763% of keys | **0** |
| needless moves, −1% nodes | 0.762% | **0** |
| needless moves, 2× nodes | 14.7% | **0** |
| load CV | 0.0221 | 0.0204 |
| max/avg (5-ring mean) | 1.085 | 1.083 |

That is zero out of 16M keys. Balance is about the same at a mean of 8, slightly worse at 2 and 4, and about 13% tighter in CV at 16 and 32.

There are two costs:

- **The window size varies.** With a mean of 8, about 0.03% of keys (e^−8) see an empty window and behave like plain ring keys.
- **The arc is effectively permanent.** If the cluster doubles, windows average 16 candidates and lookups do more work. Shrinking the arc reshuffles keys, so size it for the smallest cluster you expect.

I haven't searched for prior uses of this variant, so I make no claim that it's new.

## Weights hit a ceiling at C

LRH handles unequal servers with weighted rendezvous scores inside the window, so changing a weight is O(1). The paper leaves measuring its accuracy to future work.

It is biased. A node of weight *w* among C−1 nodes of weight 1 wins w/(w+C−1) of the keys that see it, but it is only *seen* by C/N of all keys. Relative to a weight-1 node it receives:

```text
effective weight = w · C / (w + C − 1)     → C as w → ∞
```

With 1% of nodes made heavy, from exact loads:

| configured weight | C | effective weight | heavy node's share of its fair load |
|---|---|---|---|
| 2 | 8 | 1.77 | 89% |
| 10 | 8 | 4.74 | 50% |
| 10 | 32 | 7.87 | 80% |
| 100 | 8 | 7.65 | 13% |

A server ten times larger gets half the traffic it was sized for. Raising C helps slowly: getting within 5% at w=10 would take C ≈ 171.

The older approach works: give each node tokens in proportion to its weight and score them all equally. Heavy nodes then got 99.5% of their fair load at w=10. The usual objection is that changing a weight edits the ring, and under LRH that brings the needless churn back. I measured 0.75 needless moves per necessary one when 1% of nodes went from weight 1 to 2. With a fixed arc it was zero, so weighted tokens and fixed arcs work well together.

## The speed lead is mostly binary search

The paper compares LRH with multi-probe hashing (MPCH), which looks up 8 positions and takes the closest token. LRH is 6.8× faster in its tests, and the authors correctly attribute that to MPCH doing 8 binary searches.

But ring positions are uniform hashes, so you don't need a binary search. A table indexed by the top bits of the hash puts you within a token or two. The paper mentions coarse indexing only as future work. Here are three repetitions, single-threaded, on an M3 Pro:

| ns per lookup | binary search | bucket index | index + batched prefetch |
|---|---|---|---|
| plain ring, V=256 | 253–393 | 39–41 | 16–24 |
| LRH, C=8 | 334–474 | 313–479 | 62–70 |
| MPCH, 8 probes | 2087–3011 | 287–360 | 149–238 |
| plain ring, V=2048 | not run | 48–77 | 18–28 |

This was a shared desktop and the ranges are wide, so read only the large gaps. With binary search I see LRH ahead by 5.4–6.3×, close to the paper. With an index and no batching, that lead is gone. With batching, LRH leads by 2.4–3.4×, or 1.2–1.6× against 4 probes, which balance about as well as LRH. I expected the index to help LRH more, and I haven't pinned down why it didn't.

The last row matters most. A ring with V=2048 has the *same* balance as LRH at V=256, C=8 (the CV is 0.024 for both with 50M keys), has no needless churn, and is over twice as fast here. The paper found big rings slow, but it was binary-searching them. What the big ring costs is memory: 164 MB plus a 67 MB index, against 20 MB plus 8 MB. Many cores sharing a cache would also treat it less kindly than my single thread did.

## What I'd use

- **Memory is cheap:** a plain ring with many virtual nodes and a bucket index. It is the simplest option and the fastest.
- **The ring has to stay small:** LRH's idea is good, but use a fixed arc instead of a fixed count.
- **Servers differ in size:** put the weight in the token count, not the score.
- **Only liveness changes, equal servers:** LRH as published does what it says.

The lesson applies beyond hashing: "nearest C" makes every arrival evict someone, while "everything within distance r" doesn't.
