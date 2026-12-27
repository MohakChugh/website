---
title: "Probabilistic Consensus, Audited: Five Nodes Don't Give You Ten Nines When the Faulty Ones Pick Themselves"
date: 2026-12-27
tags: [consensus, distributed-systems, raft, bft, reliability]
excerpt: "A HotOS '25 paper argues that consensus should be measured in nines, not in f. I recomputed it. Both tables reproduce. But its claim that a five-node view-change trigger gives ten nines yields 99.66% under the paper's own theorem, because faulty nodes choose themselves; the right number is 13. Nine nodes at 8% match three at 1% only near that one point, and a 1% common-cause share makes the nine-node cluster 2.8× worse. A ten-node persistence quorum loses committed data about once per 2,100 elections, not once per ten billion. The thesis survives, with smaller savings."
---

"Raft with three nodes tolerates one failure" says nothing about how often two nodes fail. [Real Life Is Uncertain. Consensus Should Be Too!](https://arxiv.org/abs/2602.11362) (HotOS '25) proposes replacing the threshold `f` with probabilities: give each machine a failure probability `p`, sum over failure configurations, and report nines.

I think that's right. But when I recomputed the numbers, several of the most attractive examples turned out to need random quorums or independent failures.

## The tables reproduce

With independent failures, everything comes from one binomial tail:

```python
from math import comb

def tail(n, p, k):                 # P(at least k of n fail)
    return sum(comb(n, i) * p**i * (1-p)**(n-i)
               for i in range(k, n + 1))
```

Raft stalls when a majority is down, so its failure probability is `tail(n, p, n//2 + 1)`. That matches all 16 Raft entries and all 12 PBFT ones, apart from last-digit truncation. The paper's best observation also holds: at `p = 1%`, five-node PBFT is 60× less likely to be unsafe than four-node PBFT, and only 1.66× more likely to stall.

Two things need care when reading the theorems:

- **Raft's "safe and live" column is only liveness.** The paper's Theorem 3.2 makes Raft safe if `N < Qper + Qvc` and `N < 2·Qvc`. Neither condition mentions failures. Crashes that keep their disks never make majority-quorum Raft unsafe, so describing a cluster as "99.88% safe" means something else, presumably losing the data.
- **One PBFT condition has its sign flipped.** Liveness is printed as `Byz ≤ Qvc_t − Qvc`. For every row in the table the right side is negative, so PBFT would never be live. The table matches `Qvc − Qvc_t`.

## Five nodes, ten nines?

In PBFT, a correct node joins a view change after hearing from `f + 1` others, which guarantees that at least one of them is correct. At `N = 100` that is 34 nodes. The paper calls this overkill: at `p = 1%`, "a random quorum of five nodes" contains a correct node with ten nines of probability.

The arithmetic is fine: `0.01^5 = 1e-10`. But a trigger quorum isn't random. It is *whichever five nodes send the message*, and Byzantine nodes can always choose to send it. The relevant event isn't "these five are all faulty". It is "five faulty nodes exist anywhere in the cluster".

The paper's Theorem 3.1 says exactly this: liveness requires `Byz < Qvc_t`. Apply it:

```python
tail(100, 0.01, 5)     # 3.4e-3  -> 99.66%, not ten nines
```

That is off by a factor of 34 million. To reach 1e-10, you need a larger trigger:

| Byzantine `p` | N = 100 | N = 400 | N = 1000 |
|---|---|---|---|
| 0.1% | 7 | 10 | 13 |
| 1% | 13 | 23 | 37 |
| 2% | 17 | 32 | 55 |
| `f + 1` | 34 | 134 | 334 |

So the broader claim survives: 13 is well below 34, and the gap widens with `N`. But the required size grows with the cluster, while the five-node argument suggests a constant.

You can get a constant if the protocol makes the quorum random, for example by using verifiable randomness to appoint a committee for each view. The threshold then has to work in both directions. Requiring all five members of a five-node committee blocks false triggers, but one faulty member can silence it, which happens 4.9% of the time. A 7-of-13 committee keeps both errors at 1.6e-11. That is a per-draw figure, so a long-lived system redrawing every view must multiply it by the number of views.

## Nine cheap nodes for three good ones

The headline economic claim is that nine nodes at `p = 8%` match three at `p = 1%`. If the nodes are 10× cheaper, that is a 3.3× saving. I get failure probabilities of 3.14e-4 and 2.98e-4, so the match is real. It is also a coincidence of where you look. Keep the 8× reliability gap and move `p`:

| Good / cheap `p` | 3 good nodes | 9 cheap nodes | Better |
|---|---|---|---|
| 0.1% / 0.8% | 3.0e-6 | 4.0e-9 | nine, by 746× |
| 0.5% / 4% | 7.5e-5 | 1.1e-5 | nine, by 6.6× |
| 1% / 8% | 3.0e-4 | 3.1e-4 | tie |
| 2% / 16% | 1.2e-3 | 7.5e-3 | three, by 6.3× |

This makes the *meaning* of `p` critical, and the paper leaves its time window open. If 1% is the fraction of time a node is down, use the third row. If it's an annual failure rate with a 24-hour replacement, a node is down about 0.003% of the time, and nine cheap nodes win by a factor of tens of millions.

No real cluster will show you that factor, because the calculation assumes independence. The paper says so, and calls correlation an open challenge. A minimal model already shows how much it matters: let a share `β` of each node's failure probability come from an event that takes out every node at once, such as a bad rollout or a spot capacity reclaim.

```python
def with_common_cause(n, p, beta):
    c = beta * p                   # everyone fails together
    q = (p - c) / (1 - c)          # independent remainder
    return c + (1 - c) * tail(n, q, n//2 + 1)
```

| `β` | 3 nodes at 1% | 9 nodes at 8% | Nine-node penalty |
|---|---|---|---|
| 0 | 3.0e-4 | 3.1e-4 | 1.05× |
| 0.1% | 3.1e-4 | 3.9e-4 | 1.28× |
| 1% | 3.9e-4 | 1.1e-3 | 2.8× |
| 5% | 7.7e-4 | 4.2e-3 | 5.5× |

The floor is `β·p`, and `N` doesn't appear in it. At `β = 1%`, even 31 cheap nodes only get down to 8.0e-4, still twice the failure probability of three good ones. Cheap nodes start with a floor 8× higher, and replication can't lower it. Spot instances in one pool are also a likely place to find a large `β`. Measure `β` before trading quality for quantity.

## The one-in-ten-billion quorum

The last example is a 100-node cluster with `p = 10%` that persists each entry on only ten nodes. Ten or more failures are common (I get 55%; the paper says 50%), but losing data requires those exact ten to fail: `0.1^10`, or one in ten billion.

That covers one way to lose an entry. The other is that the ten nodes are fine, but the next leader's quorum contains none of them. Guaranteed intersection needs `Qvc = 91`, and at `p = 10%` there are 91 live nodes only 45% of the time. So the view-change quorum has to shrink too. If it is a uniformly random set, the chance of missing all ten is:

```python
def miss(v, N=100, q=10):
    return comb(N - q, v) / comb(N, v)
```

| `Qvc` | Misses the entry | Enough live nodes |
|---|---|---|
| 51 | 4.7e-4 | ~100% |
| 70 | 1.7e-6 | 99.9999994% |
| 80 | 1.1e-8 | 99.92% |
| 86 | 5.8e-11 | 92.7% |
| 91 | 0 | 45.1% |

With a majority election quorum, a freshly committed entry is lost in about 1 of every 2,100 view changes. A Monte Carlo run with random crashes gave 459 losses in a million elections, consistent with the formula.

Shrinking both quorums together works better. At `N = 100`, two random 38-node quorums miss each other with probability 1.7e-11. That beats ten nines, and it is a 25% reduction from 51, not the 80% that ten nodes would suggest. It also requires *enforced* randomness. Real quorums are the fastest responders, and a network partition can produce two disjoint 38-node groups every time. A majority quorum is immune to that.

## What I'd take from this

- **Report nines, with a time window.** "99.97%" means little until you say whether `p` is downtime or annual failures, and whether the bad event is a stall or lost data.
- **Ask who picks the quorum.** `p^k` applies to a set fixed before the failures. If an adversary, the network or a race picks it, use the tail over all `N` nodes, or force the choice to be random.
- **Price every route to the bad event.** Shrinking one quorum often moves the risk to an intersection you weren't counting.
- **Put correlation in first.** Independent terms fall exponentially with `N`. The shared term doesn't move, so it soon becomes the whole answer.

The `f` threshold hides all of this, which is the paper's point. But a threshold is also a promise that holds *whichever* `f` nodes fail and *whoever* chooses them. Once you swap it for a probability, that choice becomes part of the model.

*All figures are my own exact calculations from the formulas above, except the Monte Carlo check and those attributed to the paper. They assume independent failures unless a common-cause term is shown.*
