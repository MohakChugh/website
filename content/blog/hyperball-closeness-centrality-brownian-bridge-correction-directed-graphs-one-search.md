---
title: "Most of HyperBall's Error Is One Number, and One Graph Search Tells You What It Is"
date: 2026-12-29
tags: ["graph-algorithms", "hyperloglog", "centrality", "sketches", "simulation"]
excerpt: "HyperBall estimates how central every node in a huge graph is, using tiny counters. A December 2026 paper shows its error is mostly shared by all nodes, and removes it with a closed-form fix for undirected graphs. I reproduced a 5-8x error cut on four graphs. The paper leaves directed graphs open, so I tried the obvious cheap thing: one exact search from the graph's core. It works on all five directed graphs I tested."
---

# Most of HyperBall's Error Is One Number, and One Graph Search Tells You What It Is

How close is a web page, on average, to every other page? An exact answer takes one graph search per node, which is hopeless for millions of nodes. **HyperBall** is a standard way to approximate it, but its answers are often around 5% off.

A new paper by Alex Hodge (arXiv 2612.43103, December 2026) shows that this 5% isn't random noise. It is mostly one mistake, shared by every node, and in an undirected graph you can work out what it is. I reproduced that result, then tried to extend it to directed graphs, which the paper leaves as future work.

## How HyperBall works

Give every node a HyperLogLog counter: a few hundred bytes that estimate how many distinct items it has seen, usually within several percent. Each counter starts with just its own node.

Then repeat: every node merges in its neighbours' counters. After `t` rounds, a node's counter estimates how many nodes lie within `t` steps. The growth from one round to the next is the number of nodes at exactly that distance, and that gives you:

- **Total distance:** add up `distance × nodes at that distance`.
- **Harmonic centrality:** add up `nodes at that distance ÷ distance`. Higher means more central.

## Why the errors don't average out

All counters must use the same hash function, or merging them would count nodes twice. So if the hash happens to make the whole graph look 6% too big, it does so for *every* node.

On four undirected graphs with 256-byte counters, at least 99% of the sampled nodes were off in the same direction in 75–86% of runs.

The paper works out how the error builds up as one node's ball grows. It behaves like a random walk, and the walk's clock is the *square* of the ball's size. In an undirected graph, you know the walk's true position at two points:

- **After one step**, the ball is the node plus its neighbours, so its size is the degree plus one.
- **At the end**, the ball is the node's whole connected component, which is easy to count exactly.

A random walk pinned at both ends is called a Brownian bridge, and the best guess in between is a straight line in the walk's own time. So subtract that line.

Suppose the counter says the component is 6% too big. For a ball covering half of it, the clock reads 0.5² = 0.25. You subtract a quarter of the total error, which is 3% of that ball's size.

## It reproduces

I wrote a small HyperBall in C and compared it with exact searches from 500 random nodes per graph, over 20–100 hashes. None of these undirected graphs are in the paper. The numbers are average errors in harmonic centrality:

| Graph | Plain, 256 B | Corrected, 256 B | Plain, 1,024 B | Corrected, 64 B |
|---|---|---|---|---|
| ca-AstroPh | 4.3% | 0.9% | 2.3% | 1.7% |
| email-Enron | 4.6% | 0.7% | 2.2% | 1.7% |
| Brightkite | 4.3% | 0.7% | 2.4% | 1.4% |
| web-NotreDame | 4.6% | 0.8% | 2.8% | 1.6% |

Across all three counter sizes, the correction cuts the error by 5 to 8 times. As the paper claims, **corrected 64-byte counters beat plain 1,024-byte ones**.

As the paper notes, this barely changes how nodes *rank*, because a shared error moves everyone together. It matters when you need the values themselves, such as when comparing two graphs.

## The gap: directed graphs

The web, citations and follower networks are all directed. There, the end of the walk is the set of nodes you can reach by following links, and counting that exactly for every node is the hard problem we started with. The paper concludes that, for general directed graphs, only the first-step correction can be used.

That does very little. On five directed graphs, it lowered the average error by 2–6%, for example from 4.0% to 3.8%.

But you don't need every node's end point. You need the *shared* error, and any large set of known size will reveal it.

Many directed graphs have a big **core**: a group of nodes that can all reach each other. Everything in the core reaches exactly the same set, and any node that links into the core reaches that set plus a little more. So:

1. Find the core (the largest strongly connected component), which takes linear time.
2. Run **one** exact search from any core node. Call the reached set `R`.
3. Hash `R` into one counter and compare its estimate with the true size. That is the shared error.
4. Pin every node's walk to it.

```python
def corrected(c, first, r_est, r_true):
    """c[t] = estimated nodes within t steps; first = 1 + out-degree."""
    e1 = c[1] - first
    e_core = r_est - r_true
    clock = (c**2 - c[1]**2) / (r_est**2 - c[1]**2)
    out = c - e1 - np.clip(clock, 0, 1) * (e_core - e1)
    out[0], out[1] = 1, first
    return out
```

Two things differ from the paper's formula: `r_est` and `r_true` come from the core instead of each node, and the clock stops at 1 for nodes that reach slightly more than `R`.

## Why borrowing the core's error is legitimate

I extended the paper's calculation to sets that only partly overlap. To first order, it gives a tidy rule: **the errors of two counters correlate by the Jaccard similarity of their sets**, meaning the size of the overlap divided by the size of the union.

I checked this with simulated 256-byte counters, 4,000 trials each:

| Jaccard similarity | Measured correlation |
|---|---|
| 0.82 | 0.81 |
| 0.50 | 0.47 |
| 0.05 | 0.05 |
| 0 | −0.01 |

A node that reaches the core ends with nearly the same set, so it has nearly the same error. A node with a tiny, separate reach has an unrelated error, and the squared clock leaves it almost untouched.

## Results on directed graphs

First, the nodes that can reach the core. "Ideal" pins each node to its own exact reach, which you couldn't afford in practice. Counters are 256 bytes:

| Graph | Plain | One search | Ideal |
|---|---|---|---|
| web-Google | 4.37% | 0.61% | 0.61% |
| web-NotreDame | 4.62% | 0.75% | 0.75% |
| soc-Epinions1 | 4.32% | 0.63% | 0.63% |
| p2p-Gnutella31 | 4.24% | 0.87% | 0.87% |
| cit-HepPh | 4.20% | 1.50% | 1.49% |

One search does as well as knowing every node's true reach.

That leaves nodes that can't reach the core. In four of the five graphs, none of those I sampled could reach more than 412 nodes. So skip the sketch: search from each one, and give up after 1,000 nodes. If the search finishes, the answer is exact.

Here is the average over all sampled nodes that have at least one outgoing link:

| Graph | Plain | First step only | One search | + small searches |
|---|---|---|---|---|
| web-Google | 4.02% | 3.79% | 0.71% | 0.50% |
| web-NotreDame | 3.94% | 3.75% | 2.25% | 1.34% |
| soc-Epinions1 | 4.13% | 4.06% | 0.60% | 0.59% |
| p2p-Gnutella31 | 4.02% | 3.84% | 0.81% | 0.78% |
| cit-HepPh | 3.75% | 3.56% | 1.55% | 1.11% |

## Where it falls short

**web-NotreDame** improves least. Its core is small, and 61% of the sampled nodes can't reach it. Many of those still reach thousands of pages, too many for a small search and too few for the core's error to say much. A few extra searches from other large groups might help, but I haven't tested that.

**Graphs with no cycles** have no core at all. A build dependency graph, for example, would need a different reference set. I haven't tested one.

My graphs are also modest (up to 876,000 nodes), and I measured accuracy, not speed.

## What to take away

- If you run HyperBall on an undirected graph and use the values, add the paper's correction. It needs two extra sums per node and no extra passes over the edges.
- On a directed graph, check how many nodes can reach the largest core. If it's most of them, one search gets nearly all of the benefit.
- The idea goes beyond graphs. When many sketches share a hash, they share an error, and **one set you can count exactly tells you about every sketch that overlaps it**.
