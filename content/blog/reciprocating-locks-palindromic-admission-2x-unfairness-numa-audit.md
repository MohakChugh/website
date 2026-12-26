---
title: "Reciprocating Locks, Audited: The 2× Unfairness Is the Steady State, the Schedule Isn't the Palindrome the Cache Argument Needs, and the NUMA Bonus Is Exactly Zero"
date: 2026-12-26
tags: [concurrency, locks, cache-coherence, numa, performance]
excerpt: "Reciprocating Locks (PPoPP 2025) replace the MCS/CLH queue with a pop-stack: LIFO within a segment, FIFO between segments, constant-time acquire and release. The paper bounds long-term unfairness at 2×. I implemented Listing 1 on an Apple M3 Pro, and with 3–5 threads on an empty non-critical section the median window sits at 2.00×, with the same two threads losing for about 13 ms at a time. The paper's cache-residency argument assumes a true palindrome (ABCDE-EDCBA), but the lock emits ABCDEDCB. The two endpoint threads get half the admissions and also the coldest cache: 1.3% residency where FIFO keeps 10%. Under random thread placement, its NUMA migration rate equals FIFO's exactly. A 1-in-16 coin flip fixes the fairness almost for free; an always-on version of the same fix gets stuck at 1.5×."
---

Queue locks such as MCS and CLH avoid a ticket lock's coherence storm by giving each waiter its own cache line to spin on. In return you manage queue nodes.

**Reciprocating Locks** (Dave Dice and Alex Kogan, PPoPP 2025, [arXiv 2501.02380](https://arxiv.org/abs/2501.02380), v10 August 2026) use a stack instead. The lock is one word, each thread needs one wait element in total, and both arrival and release are constant-time. The price is admission order: the paper bounds long-term unfairness at 2×.

I checked how often you hit that bound, and whether the claimed compensations (warmer caches, fewer NUMA migrations) hold for the schedule the lock really produces.

## The algorithm

Arriving threads `exchange` their element onto a stack (the *arrival segment*). The owner hands off along a detached *entry segment*. When that runs out, it detaches the whole arrival stack in one `exchange`. Condensed from Listing 1:

```cpp
// Acquire
E.Gate = nullptr;
WaitElement *succ = nullptr, *eos = &E;
if (auto tail = Arrivals.exchange(&E)) {
  succ = (WaitElement*)(uintptr_t(tail) & ~1);   // my successor: who I landed on
  while (!(eos = E.Gate.load(acquire))) Pause(); // local spinning
  if (succ == eos) { succ = nullptr; eos = LOCKEDEMPTY; }
}
// ... critical section ...
// Release
if (succ) { succ->Gate.store(eos, release); return; }
auto v = eos;
if (Arrivals.compare_exchange_strong(v, nullptr)) return;
Arrivals.exchange(LOCKEDEMPTY)->Gate.store(eos, release);
```

`eos` is the subtle part. An owner that took the fast path may be unable to CAS its element back out, because newer arrivals have buried it in the stack. Its address then travels down the segment as an end marker, so nobody hands ownership to a thread that has already left.

Order is LIFO within a segment and FIFO between segments, so any given thread can overtake you at most once per wait.

## The bound is the steady state

Suppose every thread re-arrives immediately. Each segment then replays the previous one in reverse, and the thread that detaches a segment re-arrives too late to be in it. This is enough to reproduce the paper's Table 2:

```python
import random
from collections import Counter

def recip(T, N, p=0.0, r=random.Random(1)):
    owner, entry, arrivals, trace = 0, [], list(range(1, T)), []
    while len(trace) < N:
        trace.append(owner)
        if not entry:                     # Release: detach the whole stack
            entry, arrivals = arrivals[::-1], []
            deferred = False
        arrivals.append(owner)            # re-arrive AFTER the detach
        owner = entry.pop(0)
        if p and entry and not deferred and r.random() < p:
            entry.append(owner)           # cede once, go to the tail
            owner, deferred = entry.pop(0), True
    return trace

print("".join("ABCDE"[i] for i in recip(5, 16)))  # AEDCBCDEAEDCBCDE
```

The period is `2(T−1)`. The two endpoint threads appear once and everyone else twice, so max/min is exactly 2 for every `T ≥ 3`. As T grows this gets less visible, not less severe. At T=64, 62 threads run 1.6% above fair share and two run 49% below it.

The pattern is also stable. In an event simulation with T=10, where one unit is a critical section plus handover, I added random non-critical time:

| Non-critical time | Max/min per 2,000 admissions |
|---|---|
| 0 | 2.01 |
| Uniform(0, 0.9) | **2.01** |
| Uniform(0, 1.5) | 1.38 |

If the jitter is shorter than one handover, no thread can overtake the one ahead of it on re-arrival, and the order never changes. Breaking the schedule takes *variance*, not just idle time.

## On real hardware

I ran the lock on an M3 Pro (6 performance cores), 7 runs of 250 ms each. The critical section increments a counter and logs the owner. Fairness is the median max/min over windows of 1,000·T admissions:

| Threads | Recipro window ratio | MCS / CLH | Recipro Mops/s | MCS | CLH | Ticket |
|---|---|---|---|---|---|---|
| 1 | – | – | 116 | 142 | 148 | 224 |
| 3 | **2.000** | 1.000 | 9.3 | 10.4 | 12.7 | 11.3 |
| 4 | **2.003** | 1.000 | 10.1 | 11.6 | 11.6 | 9.7 |
| 5 | **2.000** | 1.000 | 9.6 | 11.1 | 10.9 | 8.6 |

The T=5 trace, `CEDADECBCEDADECB…`, is Table 2 relabelled.

The same two threads stay on the losing end for about 13 ms (76 changes per second), or roughly 127,000 admissions. Something, presumably an interrupt, then reshuffles the order. **Measured over a whole 250 ms run, the ratio is only 1.26.**

Jitter breaks it here too. A random delay of up to ~26 ns leaves the ratio at 2.00, ~52 ns gives 1.86, and ~103 ns (about one 104 ns handover) gives 1.09.

On throughput, Recipro's median trails MCS and CLH at 3–5 threads. That doesn't contradict the paper, which claims the lead at high thread counts on a 128-core Altra and on Intel. My machine had background load and run-to-run ranges overlap. At 8 and 12 threads every spin lock I tested collapsed, presumably from preemption, so I omit those numbers.

## The cache argument uses a different schedule

Appendix C argues that reversal helps caches. Model a thread's surviving cache footprint as `exp(−λ·gap)`, where `gap` is the number of admissions since it last ran. By convexity, alternating short and long gaps beats FIFO's constant gap. The paper concludes that "each and every thread" does as well or better than under FIFO.

The appendix proves this for a *true* palindrome, `ABCDE-EDCBA`, where endpoints run twice in a row. The lock doesn't do that. Its endpoints have a constant gap of `2T−3`, against FIFO's `T−1`, so there is no short gap to average in. With λ set so that FIFO retains 10%:

| T=10 | Mean residency per admission | Worst thread |
|---|---|---|
| FIFO | 0.100 | 0.100 |
| True palindrome | 0.248 | 0.103 |
| **Reciprocating Locks** | 0.213 | **0.013** |

The aggregate claim survives, at 2.1× FIFO's residency. The per-thread claim does not. Endpoints get half the turns *and* start each one about 8× colder than under FIFO.

One ordering decides which schedule you get. My first simulator let the releasing thread re-arrive *before* the detach, and it produced the true palindrome with a ratio of 1.000. The real lock detaches first.

## The NUMA bonus is zero

The same appendix says that with threads placed randomly across NUMA nodes, a palindrome order migrates the lock less often than round-robin.

Take two nodes and a random balanced placement. Any handoff between two *different* threads crosses nodes with probability `(T/2)/(T−1)`. By linearity of expectation, the migration rate depends only on how many handoffs are from a thread to itself. The true palindrome has two per cycle, a `1/T` saving. FIFO has none, and neither does the lock: the detaching thread is never in the segment it detaches.

| Migrations per handoff | T=10 | T=32 |
|---|---|---|
| Closed form, FIFO = Recipro | 0.556 | 0.516 |
| Simulated FIFO | 0.552 | 0.515 |
| Simulated Recipro | 0.562 | 0.514 |
| True palindrome, closed form | 0.500 | 0.500 |

A specific placement can still go either way. The paper's separate point, that wait elements stay on their own thread's node while CLH's circulate, is unaffected.

## The fix, and how not to tune it

The paper suggests a Bernoulli trial: a new owner occasionally cedes, and its element moves to the tail of the segment. I modelled at most one deferral per segment, measured over windows of 1,000·T admissions:

| Deferral probability | Ratio, T=10 | Ratio, T=32 | Residency, T=10 |
|---|---|---|---|
| 0 | 2.00 | 2.00 | 0.213 |
| 1/1000 | 1.53 | 1.19 | 0.213 |
| 1/16 | **1.06** | **1.03** | 0.208 |
| 1 | **1.50** | **1.50** | 0.175 |

At 1/16, nearly all the unfairness goes and 98% of the residency stays. Deferring *every* time is deterministic, so it settles into a different periodic schedule at 1.5×. The randomness does the work, not the deferral. The cost is that a deferred thread waits twice, so acquisition is no longer constant-time.

## Takeaways

- **Treat 2× as the expected case** when a hot lock has short or very regular non-critical sections. With jitter above one handover it mostly disappears.
- **Measure fairness in windows.** Whole-run totals gave 1.26 where the windows gave 2.00.
- **Budget tail latency for `2T−3` intervening admissions**, not FIFO's `T−1`.
- **Pick it for its one-word size and constant-time paths**, not for NUMA-aware admission.
- **If fairness matters, add the coin flip**, at around 1/16.
