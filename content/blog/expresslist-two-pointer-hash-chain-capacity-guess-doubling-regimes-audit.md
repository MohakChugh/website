---
title: "ExpressLists: Near-Optimal Hash-Chain Proofs, If You Guess the Log's Size"
date: 2026-12-28
tags: ["data-structures", "authenticated-logs", "cryptography", "skip-lists", "simulation"]
excerpt: "A December 2026 paper links any two entries of a 4-billion-entry hash chain in at most 41 hops, using two pointers per entry. The catch is that you must fix the log's maximum size in advance. I measured what a wrong guess costs: 16× too small turns 21 hops into 157, and too large loses to a simpler rule until about 4 million entries. Switching to a bigger design each time the log doubles removes the guess, for about five extra worst-case hops at the sizes I could check exactly."
---

# ExpressLists: Near-Optimal Hash-Chain Proofs, If You Guess the Log's Size

In a hash chain, each entry's hash covers its payload and the previous entry's hash. Appending is cheap, but proving that entry 5 sits beneath entry 1,000,000 means replaying everything between them.

The usual fix is a second hash pointer that reaches further back. A proof is then a path of pointers, and the design question is where the second one should go.

*ExpressLists* (Sergio Demian Lerner, arXiv 2612.15821v2, December 2026) gives a rule whose worst case is log₂ n + O(√log n) hops. No two-pointer structure can beat log₂ n. At 2³² entries the worst case is 41 hops. Bitcoin Core's current block-index skip pointers would need 302.

The rule has a catch, which the paper states: **you must fix the maximum size before writing the first entry**. It doesn't measure what a bad guess costs, and it leaves growing the structure as an open question. I tested both.

## How the rule works

Split the log into blocks of `P` entries. An entry's position in its block decides where its second pointer goes:

- **Bit phases** jump back 2^i blocks plus one entry. Walking down a block passes each one once, so a path can subtract any number of blocks in binary.
- **Stations** jump back over one small group of positions.

With bit phases alone, every hop moves the position down by exactly one. If the start and target positions are badly aligned, you pay for a whole extra lap of the block. That gives about 2 log₂ n hops. Stations let a path shift its alignment during a lap it was already making, which removes the second lap.

The natural rival is an open pull request, [Bitcoin Core #37015](https://github.com/bitcoin/bitcoin/pull/37015). Its two-pointer rule follows a post-order tree layout, with a worst case of 2 log₂ n − 3 and no size to fix. My code reproduces every cell of that PR's lookback table, and the paper's worst cases and averages for six structures at five sizes.

## What a wrong guess costs

**Too small.** This design is built for 2¹⁶ entries, with four groups of four:

| Actual entries | Worst case | Average | Post-order worst case |
|---|---|---|---|
| 2¹⁶ (as planned) | 21 | 15.7 | 29 |
| 2¹⁷ | 33 | 17.1 | 31 |
| 2¹⁸ | 51 | 21.5 | 33 |
| 2²⁰ | 157 | 55.5 | 37 |
| 2²² | 589 | 198.9 | 41 |

Proofs still verify, but the longest jump covers only half the planned capacity. Well past that size, the worst case grows linearly, by about 9 hops per extra multiple of capacity. One doubling is enough to lose the worst-case advantage.

**Too large.** The obvious defence is to plan for 2³² entries. But the worst case depends on the *planned* size. The paper's 41-hop design already needs 39 hops with 1,024 entries, where the post-order rule needs 17. It ties the post-order worst case at 2²² entries (41 each) and overtakes it on average somewhere between 2²² and 2²⁴.

## Short lookbacks pay too

Many queries ask about something recent. I took entries at positions 500,000 to 1.5 million, looked back a uniformly random distance up to a limit, and averaged the shortest path:

| Rule | ≤10 back | ≤144 | ≤2,016 | ≤50,000 |
|---|---|---|---|---|
| Bitcoin Core today | 3.2 | 9.9 | 21.0 | 39.4 |
| Post-order (PR #37015) | 3.1 | 8.2 | 14.0 | 20.9 |
| ExpressList planned for 2²¹ | 3.7 | 12.6 | 16.5 | 19.8 |
| ExpressList planned for 2³² | 4.0 | 17.2 | 22.2 | 26.1 |

For lookbacks up to 144, the ExpressList planned for 2³² takes twice as many hops as the post-order rule, and more than Bitcoin Core's current pointers. A path has to walk to the right positions in the block before it can use them, however close the target is.

Rearranging the bit phases doesn't fix this. The paper's proof only needs each one to be passed once, so any order keeps the bound. I tried all 362,880 orders of the 2¹² design. Every one had a worst case of exactly 17, and none improved the average or the ≤144 lookback by more than 1%.

## Letting the log grow

The paper suggests dividing the index range into regimes with increasing block lengths, and leaves open whether paths that cross regimes stay short. The simplest version picks a new design every time the log doubles. An entry's pointer depends only on its own index, so nothing already written changes:

```python
from functools import lru_cache

@lru_cache
def design(L):
    """Jump table for up to 2**L entries: best near-uniform gap list."""
    options = []
    for m in range(2, L + 1):                       # m stations
        for P in range(2 * m, L + 15):              # block length
            if P << (P - m) >= 1 << L:              # capacity P * 2**B
                options.append((P + 2 * -(-P // m) - 2, m, P))
    _, m, P = min(options)
    gaps = [P // m + (i < P % m) for i in range(m)]
    jump, bit = [], 0
    for j, g in enumerate(gaps):
        jump.append(gaps[j - 1] + 1)                # station: skip one group
        for _ in range(g - 1):
            jump.append((P << bit) + 1)             # bit phase: 2**bit blocks
            bit += 1
    return jump

def skip(s):
    jump = design(max(4, s.bit_length()))           # regime = bit length of s
    return max(s - jump[s % len(jump)], 0)
```

I expected crossing regimes to be expensive, because block positions stop lining up at each boundary. It costs little. Each cell is worst case / average:

| Entries | Fixed, size guessed right | Doubling regimes | Post-order |
|---|---|---|---|
| 2¹² | 17 / 11.3 | 21 / 10.9 | 21 / 13.7 |
| 2¹⁴ | 19 / 13.7 | 23 / 13.4 | 25 / 16.7 |
| 2¹⁶ | 21 / 15.7 | 26 / 15.4 | 29 / 19.8 |
| 2¹⁸ | 24 / – | 29 / 17.4 | 33 / 22.8 |
| 2²⁰ | 27 / 20.6 | ≥34 / 20.1 | 37 / 25.8 |
| 2²⁴ | 32 / 25.3 | ≥37 / 24.6 | 45 / 31.8 |

Regime results are exact up to 2¹⁸. Above that I sampled targets, so those worst cases are lower bounds. The 2¹⁸ fixed value is the paper's.

**Doubling regimes cost 4 to 5 worst-case hops where I have exact values, and the average is slightly better than a perfect guess**, probably because early entries get shorter blocks. The paper's own tweak to the post-order rule lowers its average to 21.0 at 2²⁰ and 25.6 at 2²⁴, still about one hop behind regimes.

I also built a SHA-256 chain of 4,096 entries with this code. All 300 random proofs verified, and flipping one bit of the target's hash broke each one.

## What regimes don't fix

**Append state.** Each new entry needs the hash its second pointer refers to, so a writer has to keep every hash that a future entry will use. Peak hashes held while writing the first 2²⁰ entries: 21 for post-order, 91,182 (2.9 MB) for an ExpressList planned for 2²¹, and 213,762 (6.8 MB) for regimes in a log that grows to 2²⁶. That's irrelevant if the writer keeps the whole log, but it rules out a small append-only device.

**Finding the path.** For a fixed size, the paper computes a path directly from the two endpoints. I have no equivalent for regimes, and no proof of a bound. My numbers come from searching for shortest paths, which a prover can do but an index lookup can't afford.

**Conflicting histories.** A hash is copied into every entry that points to it. A dishonest writer can put different versions in different copies, so two paths to the same entry reveal different contents, with no hash collision. As the paper says, either fix the path as a function of its endpoints or have someone check every copied hash.

## Which one to use

- **Proof size is what matters:** use a Merkle Mountain Range. At 2³² entries it needs about 32 hashes. An ExpressList proof needs about 43, plus the payload of every entry on the path.
- **An in-memory ancestor index, or a writer with little state:** use the post-order rule. It needs no size, handles short lookbacks best, and has a simple greedy walk.
- **Every entry must be checkable with one constant-size hash, and the final size is known:** use an ExpressList. The paper's target is fraud proofs over execution traces, where the length is bounded up front.
- **The same, but the size is unknown:** use doubling regimes, once someone has proved a bound. Until then, compute the worst case for your own maximum size. Don't plan for 2³² just to be safe.
