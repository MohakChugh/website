---
title: "Exact Low-Temperature Sampling From Samples Alone, Until You Add a Timeout"
date: 2026-12-31
tags: ["algorithms", "sampling", "llm-inference", "probability", "statistics"]
excerpt: "A new ICLR 2027 paper samples exactly at temperature 1/k from a generator whose probabilities you can't see, using about 3,400 draws where rejection needs 2 million. I reproduced it, then added a budget cap: the output is no longer exact. A relabelling trick fixes that for about 1.1× to 2× the samples. Reading parallel results in completion order is a bigger problem, and it biased every method I tested."
---

# Exact Low-Temperature Sampling From Samples Alone, Until You Add a Timeout

Lowering the temperature of a distribution to 1/k means picking each outcome with probability proportional to `p^k`. That's easy with logits. But the probability that a language model *ends up* at the answer "42" is a sum over every reasoning path that gets there, and nobody can compute it. All you can do is run the model and look at the answer.

Yan et al. (arXiv 2612.47133, ICLR 2027) show how to sample from `p^k` exactly using only those runs, at close to the lowest possible cost. I reproduced its cost figures, then did what any production system would do: I put a limit on the number of samples.

## Two obvious methods

**Rejection:** draw k samples and keep the answer if they all agree. This is exact but slow. With a million equally likely outcomes and k = 2, it takes about 2 million draws.

**First collision:** keep drawing until some answer has appeared k times, then return it. This is fast, thanks to the birthday paradox, but biased.

The paper gets exactness at roughly the speed of the second.

## The collision map

Draw until some label appears k times. Call that a block. It has a winner `y` and a set `A` of other labels seen along the way. Turn it into a function on labels:

- if `x` is in `A`, leave it alone
- otherwise, send it to `y`

If `x` already follows the target distribution, it still does after this function is applied. The reason is a symmetry. A block that moves `x` to `y` contains `y` k times and `x` never. Rename every `y` to `x` and you get a block that moves `y` to `x`. The only change in its probability is `p(y)^k` becoming `p(x)^k`, which is exactly the balance the target needs.

But you don't have a starting `x` that follows the target. Coupling from the past (CFTP) removes the need for one. Keep composing functions from new blocks, with each new one applied *first*, until the composition sends every label to the same place. That place is an exact sample.

```python
from collections import Counter

def block(draw, k):
    """Draw until some label appears k times."""
    seen = Counter()
    while True:
        y = draw()
        seen[y] += 1
        if seen[y] == k:
            return y, set(seen) - {y}, sum(seen.values())

def compose(d, exc, y, others):
    """G <- G∘F, with G stored as a default d plus exceptions."""
    g = lambda x: exc.get(x, d)
    return g(y), {x: g(x) for x in others if g(x) != g(y)}

def collision_cftp(draw, k):
    y, others, n = block(draw, k)
    d, exc = y, {x: x for x in others}
    while exc:
        y, others, m = block(draw, k)
        d, exc = compose(d, exc, y, others)
        n += m
    return d, n
```

My simulations match the paper. On a fair coin at k = 4 it reports 46.5 samples per output, and I measured 46.50. On about a million equal labels at k = 2 it reports about 3,400, and I measured 3,419.

## What a cap does

The proof assumes every run finishes. With CFTP, how long a run takes can depend on what it returns. If you drop the slow runs, you drop some answers more often than others. Retrying after a timeout has the same effect.

The paper doesn't discuss this, so I checked it with exact fractions on small cases. Take `p = (1/2, 1/4, 1/8, 1/8)` and k = 2, where the top label should come out 72.73% of the time. Among runs that finish within 7 samples, it comes out 73.17%.

I expected a larger gap. The worst case I found was 50 labels with Zipf probabilities at k = 4, where the target for the top label is 92.39%:

| Cap set so this share of runs finish | Paper's sampler | Cap-safe version (below) |
|---|---|---|
| 10% | 93.99% | 92.35% |
| 25% | 94.04% | 92.36% |
| 50% | 93.71% | 92.42% |
| 90% | 92.83% | 92.42% |
| 99% | 92.50% | 92.42% |

At the 25% cap, every other answer combined drops from 7.6% to 6.0%, so the less likely answers lose about a fifth of their share.

There's a simple limit on the damage: **the bias can't exceed the fraction of runs you cut off.** The full distribution is a mix of finished and unfinished runs, so removing 1% of runs can shift any probability by at most one percentage point.

Rejection doesn't have this problem. How many groups fail tells you nothing about which answer eventually wins.

## A version that survives the cap

James Fill published a general fix for this kind of problem in 1998. It needs an extra step that is often hard: generating randomness consistent with a path you've already taken. Here the renaming symmetry does that for free.

1. Draw one sample as an anchor. Set `x` to the anchor.
2. Draw a fixed number of blocks, moving `x` through each one.
3. Whenever a block moves `x` to a new label, rename that block's winner to the *old* `x`. The renamed block now points backwards.
4. Compose the renamed blocks. If they send every label to one place, return `x`. Otherwise, start again from the anchor with new blocks.

```python
def cap_safe(draw, k, blocks):
    anchor, n = draw(), 1
    while True:
        x, d, exc = anchor, None, None
        for _ in range(blocks):
            y, others, m = block(draw, k)
            n += m
            if x not in others and x != y:
                x, y = y, x      # move x, relabel the winner
            if exc is None:
                d, exc = y, {o: o for o in others}
            else:
                d, exc = compose(d, exc, y, others)
        if not exc:
            return x, n
```

Why it works: by the same symmetry, the probability of ending at `x`, being accepted and using `n` samples is

```text
q(x) / q(anchor) × P(renamed blocks all lead to the anchor, using n samples)
```

The second factor doesn't mention `x`. So the answer is independent of the sample count, and no cap can bias it.

This argument is mine and isn't covered by the paper's Lean proofs, so I tested it two ways. Exact enumeration on four small distributions found the output independent of the length for every anchor, every length up to the limit (12 or 16 samples) and one to four blocks. In 15 million simulated outputs on a 1,000-label Zipf distribution at k = 3, the top label came out 83.190% of the time against a target of 83.191%.

You must choose the number of blocks before each attempt starts. You can base it on earlier attempts, but you can't extend an attempt that's going badly.

## What it costs

Average samples per output, without a cap:

| Distribution | Paper's sampler | Cap-safe | Rejection |
|---|---|---|---|
| Fair coin, k = 2 | 5.0 | 10.1 | 4.0 |
| Zipf, 50 labels, k = 4 | 106 | 171 | 793 |
| One 20% answer plus 40 at 2%, k = 4 | 79 | 121 | 1,285 |
| 1,048,576 equal labels, k = 2 | 3,419 | 3,876 | 2,097,152 |

The k = 4 rows use the best block count I found, which was 6 for Zipf and 5 for the other. When one answer dominates or there are few labels, plain rejection is cheap and already cap-safe, so use that.

## The bigger problem: completion order

If you run 32 generations in parallel and handle each one as it finishes, short generations arrive first. If some answers tend to come from shorter generations, your samples are no longer independent draws from `p`.

I simulated this on the Zipf case with 32 parallel requests, starting fresh for each output, with no cap. The target is still 92.39%:

| Sampler | All answers equally fast | Top answer 30% faster |
|---|---|---|
| Paper's sampler | 92.35% | 95.85% |
| Cap-safe | 92.40% | 93.40% |
| Rejection | 92.36% | 93.05% |

No sampler can fix this, because its input is already wrong. The paper's own latency tests avoid it by reading results in request order. Do the same, even when a later request finishes first.

## What I'd do

- **No cap, or one that almost never triggers:** use the paper's sampler. The bias is at most your cutoff rate.
- **A tight budget:** use the cap-safe version, or rejection if one answer dominates.
- **Either way:** consume results in request order.

My label distributions and the 30% speed gap are synthetic. I didn't rerun the paper's language model experiments, where it reports 16 to 384 times fewer generations than rejection at k = 4.

**Sources:** Yan et al., "Exact Probability Powering from Samples Alone at the Collision Scale", [arXiv 2612.47133](https://arxiv.org/abs/2612.47133), with [code](https://github.com/sarinstein-yan/exact-probability-powering). Fill, "An interruptible algorithm for perfect sampling via Markov chains", Annals of Applied Probability, 1998.
